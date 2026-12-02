import os
import cv2 as cv
import numpy as np

from stages import (
    s0_load,
    s1_preprocess,
    s2_gradient,
    s3_profile,
    s4_edge_candidates,
    s5_decode,
)


def run_stages_until_5(frame_or_path, mm_per_px=None, roi=None, max_work_dim=640):
    """Run pipeline stages S0..S5 on an image path or BGR numpy array."""
    if isinstance(frame_or_path, (str, os.PathLike)):
        state = s0_load.run(
            image_path=str(frame_or_path),
            mm_per_px=mm_per_px,
            roi=roi,
            max_work_dim=max_work_dim,
        )
    else:
        state = s0_load.run(
            bgr=frame_or_path,
            mm_per_px=mm_per_px,
            roi=roi,
            max_work_dim=max_work_dim,
        )

    state = s1_preprocess.run(state)
    state = s2_gradient.run(state)
    state = s3_profile.run(state)
    state = s4_edge_candidates.run(state)
    state = s5_decode.run(state)
    return state


class EdgeTracker:

    def __init__(
        self,
        max_distance=30,
        confirmation_frames=3,
        max_missing_frames=3,
        collective_threshold=5,
        process_noise=1e-2,
        measurement_noise=1e-1,
        velocity_threshold=2.0,
        velocity_smoothing=0.3,
        default_velocity_var=1.0,
        min_velocity_var=0.05,
        min_tracks_for_container=2,
        reverse_direction=False,
        new_edge_ratio=0.1,
        match_transition=True,
        min_decode_confidence=0.0,
        filter_black_padding=True,
        black_thresh=15,
    ):

        self.max_distance = max_distance
        self.confirmation_frames = confirmation_frames
        self.max_missing_frames = max_missing_frames
        self.collective_threshold = collective_threshold

        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

        # Max allowed difference (px/frame) between an edge's velocity
        # and the container velocity before it is flagged as inconsistent
        self.velocity_threshold = velocity_threshold

        # Exponential smoothing factor for the container velocity (0..1).
        # Higher = reacts faster, lower = smoother.
        self.velocity_smoothing = velocity_smoothing

        # Velocity variance used when the container velocity is unknown
        self.default_velocity_var = default_velocity_var

        # Lower bound on the seeded velocity variance (never be 100% sure)
        self.min_velocity_var = min_velocity_var

        # Minimum number of reliable tracks needed to estimate the
        # container velocity
        self.min_tracks_for_container = min_tracks_for_container

        # Truck direction of movement
        self.reverse_direction = reverse_direction

        # New edges may only appear within this fraction of the width,
        # measured from the side the truck enters from:
        #   reverse_direction=False -> x <= ratio * width
        #   reverse_direction=True  -> x >= (1 - ratio) * width
        self.new_edge_ratio = new_edge_ratio

        # Gate associations by Stage 5 segment transition (class_left, class_right)
        # or gradient polarity when available
        self.match_transition = match_transition

        # Ignore Stage 5 detections below this decode_confidence (0.0 disables gating)
        self.min_decode_confidence = min_decode_confidence

        # Filter out Stage 4/5 edges that fall on black border/padding columns
        self.filter_black_padding = filter_black_padding
        self.black_thresh = black_thresh

        self._tracks = []
        self.next_id = 0

        self.frame_count = 0

        # Shared container motion estimate
        self.container_velocity = 0.0
        self.container_velocity_var = default_velocity_var
        self.has_container_velocity = False

    # --------------------------------------------------
    # Kalman Filter initialization
    # --------------------------------------------------

    def _create_kalman(self, initial_x, initial_velocity=0.0, velocity_var=1.0):

        kalman = cv.KalmanFilter(2, 1)

        # State: [x, velocity]
        kalman.transitionMatrix = np.array(
            [
                [1, 1],
                [0, 1]
            ],
            dtype=np.float32
        )

        # Measurement: x only
        kalman.measurementMatrix = np.array(
            [
                [1, 0]
            ],
            dtype=np.float32
        )

        kalman.processNoiseCov = np.eye(
            2,
            dtype=np.float32
        ) * self.process_noise

        kalman.measurementNoiseCov = np.array(
            [[self.measurement_noise]],
            dtype=np.float32
        )

        # Position variance = 1, velocity variance = how sure we are
        # about the seeded velocity
        kalman.errorCovPost = np.array(
            [
                [1.0, 0.0],
                [0.0, velocity_var]
            ],
            dtype=np.float32
        )

        kalman.statePost = np.array(
            [
                [initial_x],
                [initial_velocity]
            ],
            dtype=np.float32
        )

        return kalman

    # --------------------------------------------------
    # Normalize Stage 4/5 edge dicts or raw x coordinates
    # --------------------------------------------------

    @staticmethod
    def _normalize_edge(edge):
        if isinstance(edge, dict):
            x = edge.get("x_subpx", edge.get("x_px", edge.get("x")))
            if x is None:
                raise ValueError(f"Edge dict missing x position: {edge}")
            return {
                "x": float(x),
                "polarity": edge.get("polarity"),
                "grad_val": edge.get("grad_val"),
                "class_left": edge.get("class_left"),
                "class_right": edge.get("class_right"),
            }
        return {
            "x": float(edge),
            "polarity": None,
            "grad_val": None,
            "class_left": None,
            "class_right": None,
        }

    def _extract_stage_inputs(self, detected_edges, width):
        """Accept a Stage 4/5 state dict, a list of edge dicts, or raw x coords."""
        if isinstance(detected_edges, dict):
            state = detected_edges
            if width is None:
                width = state["width"]
            ax0, _, ax1, _ = state.get("active_roi", (0, 0, width, state.get("height", 0)))
            self._active_bounds = (ax0, ax1)
            conf = state.get("decode_confidence")
            if conf is not None and conf < self.min_decode_confidence:
                return [], width
            if "decoded_edges" in state:
                edges = state["decoded_edges"]
            else:
                edges = state.get("edge_candidates", [])

            if self.filter_black_padding and "gray_u8" in state and edges:
                gray = state["gray_u8"]
                col_active = gray.max(axis=0) > self.black_thresh
                w = len(col_active)
                filtered = []
                for e in edges:
                    xi = int(round(e.get("x_subpx", e.get("x_px", e.get("x", 0)))))
                    lo = max(0, xi - 2)
                    hi = min(w, xi + 3)
                    if hi > lo and bool(col_active[lo:hi].all()):
                        filtered.append(e)
                edges = filtered

            return edges, width

        if width is None:
            raise ValueError("width is required when passing an edge list")
        self._active_bounds = (0, width)
        return detected_edges, width

    def _is_compatible_detection(self, track, detection):
        if not self.match_transition:
            return True
        if (
            track["class_left"] is not None
            and track["class_right"] is not None
            and detection["class_left"] is not None
            and detection["class_right"] is not None
        ):
            return (
                track["class_left"] == detection["class_left"]
                and track["class_right"] == detection["class_right"]
            )
        if track["polarity"] is not None and detection["polarity"] is not None:
            return track["polarity"] == detection["polarity"]
        return True

    # --------------------------------------------------
    # Create a new track
    # --------------------------------------------------

    def _create_track(self, detection):
        det = self._normalize_edge(detection)
        x = det["x"]

        # Seed velocity from the container if we know it
        if self.has_container_velocity:
            initial_velocity = self.container_velocity
            velocity_var = self.container_velocity_var
        else:
            initial_velocity = 0.0
            velocity_var = self.default_velocity_var

        track = {
            "id": self.next_id,

            "kalman": self._create_kalman(
                x,
                initial_velocity=initial_velocity,
                velocity_var=velocity_var
            ),

            "initial_x": float(x),
            "current_x": float(x),
            "raw_x": float(x),
            "predicted_x": float(x),

            "velocity": float(initial_velocity),
            "displacement": 0.0,

            "polarity": det["polarity"],
            "grad_val": det["grad_val"],
            "class_left": det["class_left"],
            "class_right": det["class_right"],

            "age": 1,
            "hits": 1,
            "consecutive_hits": 1,
            "misses": 0,

            "state": "tentative",

            "previous_x": float(x),

            "history": [float(x)],

            "collective_error": 0.0,
            "movement_valid": True,

            "velocity_error": 0.0,
            "velocity_valid": True
        }

        self._tracks.append(track)

        self.next_id += 1

    # --------------------------------------------------
    # Entry zone check for new edges
    # --------------------------------------------------

    def _is_in_entry_zone(self, x, width):
        ax0, ax1 = getattr(self, "_active_bounds", (0, width))
        limit = self.new_edge_ratio * max(1, ax1 - ax0)

        if self.reverse_direction:
            return x >= ax1 - limit

        return x <= ax0 + limit

    # --------------------------------------------------
    # Predict all existing tracks
    # --------------------------------------------------

    def _predict_tracks(self):

        for track in self._tracks:

            prediction = track["kalman"].predict()

            predicted_x = float(prediction[0, 0])

            track["predicted_x"] = predicted_x

            track["age"] += 1

    # --------------------------------------------------
    # Associate detections with predicted tracks
    # --------------------------------------------------

    def _associate_detections(self, detected_edges):

        # Normalize and sort in the truck's direction of travel
        detected_edges = sorted(
            (self._normalize_edge(edge) for edge in detected_edges),
            key=lambda det: det["x"],
            reverse=self.reverse_direction,
        )

        gate = (
            min(float(self.max_distance), max(12.0, 2.2 * abs(self.container_velocity) + 6.0))
            if self.has_container_velocity
            else float(self.max_distance)
        )

        candidates = []

        for track_index, track in enumerate(self._tracks):

            for detection_index, detection in enumerate(detected_edges):

                if not self._is_compatible_detection(track, detection):
                    continue

                distance = abs(
                    track["predicted_x"] - detection["x"]
                )

                if distance <= gate:

                    candidates.append(
                        (distance, track_index, detection_index)
                    )

        # Closest matches first
        candidates.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_detections = set()

        matches = []

        for distance, track_index, detection_index in candidates:

            if track_index in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

            matches.append(
                (track_index, detection_index)
            )

        unmatched_tracks = [
            i for i in range(len(self._tracks))
            if i not in matched_tracks
        ]

        unmatched_detections = [
            i for i in range(len(detected_edges))
            if i not in matched_detections
        ]

        return (
            matches,
            unmatched_tracks,
            unmatched_detections,
            detected_edges
        )

    # --------------------------------------------------
    # Validate collective movement (raw frame-to-frame motion)
    # --------------------------------------------------

    def _validate_collective_movement(self, matches, detections):

        movements = []

        for track_index, detection_index in matches:

            track = self._tracks[track_index]

            movement = (
                detections[detection_index]["x"] - track["previous_x"]
            )

            movements.append(
                (track_index, movement)
            )

        if len(movements) < 2:

            for track_index, _ in movements:
                self._tracks[track_index]["collective_error"] = 0.0
                self._tracks[track_index]["movement_valid"] = True

            return

        # Median displacement of all matched edges
        median_movement = np.median(
            [movement for _, movement in movements]
        )

        for track_index, movement in movements:

            error = abs(movement - median_movement)

            track = self._tracks[track_index]

            track["collective_error"] = float(error)

            track["movement_valid"] = bool(
                error <= self.collective_threshold
            )

    # --------------------------------------------------
    # Update matched tracks
    # --------------------------------------------------

    def _update_tracks(self, matches, detections):

        for track_index, detection_index in matches:

            track = self._tracks[track_index]

            detection = detections[detection_index]

            measurement = np.array(
                [[detection["x"]]],
                dtype=np.float32
            )

            corrected = track["kalman"].correct(
                measurement
            )

            track["previous_x"] = track["current_x"]

            track["current_x"] = float(corrected[0, 0])
            track["raw_x"] = float(detection["x"])

            track["velocity"] = float(corrected[1, 0])

            track["displacement"] = (
                track["current_x"] - track["initial_x"]
            )

            if detection["polarity"] is not None:
                track["polarity"] = detection["polarity"]
            if detection["grad_val"] is not None:
                track["grad_val"] = detection["grad_val"]
            if detection["class_left"] is not None:
                track["class_left"] = detection["class_left"]
            if detection["class_right"] is not None:
                track["class_right"] = detection["class_right"]

            track["hits"] += 1
            track["consecutive_hits"] += 1
            track["misses"] = 0

            track["history"].append(track["current_x"])

            # Confirm only after enough successful detections
            if track["consecutive_hits"] >= self.confirmation_frames:

                track["state"] = "confirmed"

            else:

                track["state"] = "tentative"

    # --------------------------------------------------
    # Compare edge velocities and estimate container velocity
    # --------------------------------------------------

    def _update_container_velocity(self, matches):

        # Only tracks matched THIS frame have fresh velocities
        matched_tracks = [
            self._tracks[track_index]
            for track_index, _ in matches
        ]

        confirmed = [
            track for track in matched_tracks
            if track["state"] == "confirmed"
        ]

        # Reliable = confirmed and moving consistently with the others
        reliable = [
            track for track in confirmed
            if track["movement_valid"]
        ]

        if len(reliable) < self.min_tracks_for_container:

            # Not enough edges to compare against each other
            for track in confirmed:
                track["velocity_error"] = 0.0
                track["velocity_valid"] = True

            return

        velocities = np.array(
            [track["velocity"] for track in reliable],
            dtype=np.float64
        )

        # Median is robust against a few bad edges
        median_velocity = float(np.median(velocities))

        # Robust spread estimate (MAD scaled to a standard deviation)
        mad = float(np.median(np.abs(velocities - median_velocity)))
        sigma = 1.4826 * mad

        measured_var = float(
            np.clip(
                sigma ** 2,
                self.min_velocity_var,
                self.default_velocity_var
            )
        )

        # Smooth the container velocity over time
        if not self.has_container_velocity:

            self.container_velocity = median_velocity
            self.has_container_velocity = True

        else:

            alpha = self.velocity_smoothing

            self.container_velocity = (
                alpha * median_velocity
                + (1.0 - alpha) * self.container_velocity
            )

        self.container_velocity_var = measured_var

        # Compare every confirmed edge's velocity to the group median
        for track in confirmed:

            error = abs(track["velocity"] - median_velocity)

            track["velocity_error"] = float(error)

            track["velocity_valid"] = (
                error <= self.velocity_threshold
            )

    # --------------------------------------------------
    # Manage missing tracks and new detections
    # --------------------------------------------------

    def _manage_track_lifecycle(
        self,
        unmatched_tracks,
        unmatched_detections,
        detections,
        width
    ):
        ax0, ax1 = getattr(self, "_active_bounds", (0, width))

        # Handle missing tracks (delete immediately if predicted position exited active bounds)
        for track_index in unmatched_tracks:

            track = self._tracks[track_index]

            track["misses"] += 1
            track["consecutive_hits"] = 0

            exited = track["predicted_x"] < (ax0 - 3) or track["predicted_x"] > (ax1 + 3)
            if exited or track["misses"] > self.max_missing_frames:
                track["state"] = "deleted"
            else:
                track["state"] = "lost"

        # Remove deleted tracks
        self._tracks = [
            track for track in self._tracks
            if track["state"] != "deleted"
        ]

        # Spawn new tracks for unmatched detections in the entry zone that don't overlap an active track
        for detection_index in unmatched_detections:
            det = detections[detection_index]
            if not self._is_in_entry_zone(det["x"], width):
                continue
            if any(abs(t["current_x"] - det["x"]) < 6.0 for t in self._tracks):
                continue
            self._create_track(det)    # starts as "tentative"

    # --------------------------------------------------
    # Main update function
    # --------------------------------------------------

    def update(self, detected_edges, width=None):
        """
        Update tracks with edges from Stage 5 (`s5_decode.run`), Stage 4,
        a list of edge dicts (`decoded_edges` / `edge_candidates`), or raw x coords.
        """
        detected_edges, width = self._extract_stage_inputs(detected_edges, width)

        self.frame_count += 1

        # 1. Predict existing tracks
        self._predict_tracks()

        # 2. Associate detections
        (
            matches,
            unmatched_tracks,
            unmatched_detections,
            detections
        ) = self._associate_detections(detected_edges)

        # 3. Validate collective movement
        self._validate_collective_movement(
            matches,
            detections
        )

        # 4. Correct Kalman Filters
        self._update_tracks(
            matches,
            detections
        )

        # 5. Compare edge velocities, update container velocity
        self._update_container_velocity(matches)

        # 6. Manage new and missing tracks
        self._manage_track_lifecycle(
            unmatched_tracks,
            unmatched_detections,
            detections,
            width
        )

        return self.get_confirmed_edges()

    def update_from_frame(self, frame_or_path, mm_per_px=None, roi=None, max_work_dim=640):
        """Run stages S0..S5 on a frame/image path and update edge tracks."""
        s5 = run_stages_until_5(
            frame_or_path,
            mm_per_px=mm_per_px,
            roi=roi,
            max_work_dim=max_work_dim,
        )
        return self.update(s5), s5

    # --------------------------------------------------
    # Get confirmed edges
    # --------------------------------------------------

    def get_confirmed_edges(self):

        return [
            {
                "id": track["id"],
                "x": track["current_x"],
                "raw_x": track["raw_x"],
                "velocity": track["velocity"],
                "displacement": track["displacement"],
                "state": track["state"],
                "polarity": track["polarity"],
                "class_left": track["class_left"],
                "class_right": track["class_right"],
                "collective_error": track["collective_error"],
                "velocity_error": track["velocity_error"],
                "velocity_valid": track["velocity_valid"]
            }
            for track in self._tracks
            if track["state"] == "confirmed"
        ]

    # --------------------------------------------------
    # Get all tracks
    # --------------------------------------------------
    @property
    def tracks(self):

        return tuple(self._tracks)

    # --------------------------------------------------
    # Get displacements
    # --------------------------------------------------
    @property
    def displacements(self):

        return {
            track["id"]: track["displacement"]
            for track in self._tracks
            if track["state"] == "confirmed"
        }


def estimate_step_displacement(tracker):
    """Estimate frame-to-frame container displacement (px) from matched edge tracks."""
    reliable_dx = [
        t["current_x"] - t["previous_x"]
        for t in tracker.tracks
        if t["state"] == "confirmed"
        and t["misses"] == 0
        and t["movement_valid"]
        and t["velocity_valid"]
    ]
    if len(reliable_dx) >= 2:
        return float(np.median(reliable_dx))

    matched_dx = [
        t["current_x"] - t["previous_x"]
        for t in tracker.tracks
        if t["misses"] == 0 and t["hits"] >= 2
    ]
    if matched_dx:
        return float(np.median(matched_dx))

    return float(tracker.container_velocity) if tracker.has_container_velocity else 0.0


class ContainerStitcher:
    """Saves ROI tiles every ROI-width displacement and concatenates them with minimal overlap error."""

    def __init__(self, out_dir="", save_tiles=True):
        self.out_dir = out_dir
        self.save_tiles = save_tiles
        self.tiles = []
        self.panorama = None
        self.roi_w = None
        self.roi_bounds = None
        self.disp_since_last = 0.0
        self.total_disp = 0.0
        self.prev_roi = None
        self.prev_disp = 0.0
        self.last_roi = None

    def _extract_roi(self, s5):
        h, w = s5["height"], s5["width"]
        if self.roi_bounds is None:
            ax0, ay0, ax1, ay1 = s5.get("active_roi", (0, 0, w, h))
            if s5.get("is_padded", False) and (ax1 - ax0) > 24:
                ax0 += 2
                ax1 -= 2
            self.roi_bounds = (ax0, ay0, ax1, ay1)
            self.roi_w = max(1, ax1 - ax0)
        ax0, ay0, ax1, ay1 = self.roi_bounds
        return s5["bgr"][ay0:ay1, ax0:ax1].copy()

    def _save_tile(self, tile_img):
        idx = len(self.tiles)
        self.tiles.append(tile_img)
        if self.save_tiles and self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            cv.imwrite(os.path.join(self.out_dir, f"tile_{idx:03d}.png"), tile_img)

    def _append_tile(self, tile_img, overlap_px, direction):
        overlap_px = max(0, min(self.roi_w - 1, int(round(overlap_px))))
        if self.panorama is None:
            self.panorama = tile_img.copy()
            return
        if direction < 0:
            chunk = tile_img[:, overlap_px:]
            if chunk.shape[1] > 0:
                self.panorama = np.hstack([self.panorama, chunk])
        else:
            chunk = tile_img[:, : self.roi_w - overlap_px]
            if chunk.shape[1] > 0:
                self.panorama = np.hstack([chunk, self.panorama])

    def update(self, s5, step_dx):
        roi_img = self._extract_roi(s5)
        self.last_roi = roi_img

        if self.panorama is None:
            self._save_tile(roi_img)
            self._append_tile(roi_img, 0, -1)
            self.disp_since_last = 0.0
            self.prev_roi = roi_img
            self.prev_disp = 0.0
            return

        self.disp_since_last += step_dx
        self.total_disp += step_dx

        if abs(self.disp_since_last) >= self.roi_w:
            curr_err = abs(self.disp_since_last) - self.roi_w
            if self.prev_roi is not None and curr_err > 1.0 and abs(self.prev_disp) > 0.5 * self.roi_w:
                overlap = self.roi_w - abs(self.prev_disp)
                self._save_tile(self.prev_roi)
                self._append_tile(self.prev_roi, overlap, self.prev_disp)
                self.disp_since_last = step_dx
            else:
                self._save_tile(roi_img)
                self._append_tile(roi_img, 0, self.disp_since_last)
                self.disp_since_last = 0.0

        self.prev_roi = roi_img
        self.prev_disp = self.disp_since_last

    def finalize(self, out_path=None):
        if self.panorama is None or self.last_roi is None:
            return None
        rem = abs(self.disp_since_last)
        if rem >= 4.0:
            overlap = max(0, self.roi_w - int(round(rem)))
            self._save_tile(self.last_roi)
            self._append_tile(self.last_roi, overlap, self.disp_since_last)
            self.disp_since_last = 0.0
        save_path = out_path or (os.path.join(self.out_dir, "full_container.png") if self.out_dir else None)
        if save_path and self.panorama is not None:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            cv.imwrite(save_path, self.panorama)
        return self.panorama