from io import BytesIO

import numpy as np
from PIL import Image


class CropAnalyzer:
    """Detect the centered crop state from a downward RGB image.

    The Unreal demonstration encodes its three simulated crop states with
    intentionally vivid colors: red mature crops, yellow stressed crops, and
    green seedlings.  The component closest to the camera center is the crop
    assigned to the current scan station.  Texture is retained as a secondary
    descriptive measurement; it is not a plant-health diagnosis.
    """

    METHOD_VERSION = "centered_crop_color_and_texture_v2"
    VISUAL_STATE_PROFILES = {
        "red": {
            "crop_state": "mature",
            "density": "dense",
            "recommended_task": "inspection",
        },
        "yellow": {
            "crop_state": "stressed",
            "density": "moderate",
            "recommended_task": "watering",
        },
        "green": {
            "crop_state": "seedling",
            "density": "sparse",
            "recommended_task": "planting",
        },
    }

    def __init__(
            self,
            sparse_threshold=5.2,
            dense_threshold=5.85,
            edge_threshold=16
    ):
        self.sparse_threshold = sparse_threshold
        self.dense_threshold = dense_threshold
        self.edge_threshold = edge_threshold

    @staticmethod
    def _color_masks(rgb):
        red = rgb[..., 0].astype(np.float32)
        green = rgb[..., 1].astype(np.float32)
        blue = rgb[..., 2].astype(np.float32)
        return {
            # These thresholds intentionally reject the less saturated brown
            # soil and green lane material while retaining the vivid crop
            # materials used by the saved Unreal farm.
            "red": (
                (red > 220)
                & (red > green * 1.50)
                & (red > blue * 1.70)
            ),
            "yellow": (
                (red > 190)
                & (green > 170)
                & (blue < 130)
                & (red < green * 1.45)
            ),
            "green": (
                (green > 180)
                & (green > red * 1.25)
                & (green > blue * 1.40)
            ),
        }

    def _detect_center_crop(self, rgb):
        """Return the vivid crop component nearest the image center."""
        height, width = rgb.shape[:2]
        center_x = width / 2.0
        center_y = height / 2.0
        minimum_pixels = max(20, int(height * width * 0.001))
        maximum_distance = min(height, width) * 0.18
        best = None

        for color, mask in self._color_masks(rgb).items():
            visited = np.zeros(mask.shape, dtype=bool)
            for start_y, start_x in zip(*np.nonzero(mask)):
                if visited[start_y, start_x]:
                    continue

                frontier = [(int(start_y), int(start_x))]
                visited[start_y, start_x] = True
                pixel_count = 0
                x_total = 0
                y_total = 0
                while frontier:
                    y, x = frontier.pop()
                    pixel_count += 1
                    x_total += x
                    y_total += y
                    for delta_y, delta_x in (
                        (1, 0), (-1, 0), (0, 1), (0, -1)
                    ):
                        neighbor_y = y + delta_y
                        neighbor_x = x + delta_x
                        if not (
                            0 <= neighbor_y < height
                            and 0 <= neighbor_x < width
                        ):
                            continue
                        if (
                            mask[neighbor_y, neighbor_x]
                            and not visited[neighbor_y, neighbor_x]
                        ):
                            visited[neighbor_y, neighbor_x] = True
                            frontier.append((neighbor_y, neighbor_x))

                if pixel_count < minimum_pixels:
                    continue
                component_x = x_total / pixel_count
                component_y = y_total / pixel_count
                center_distance = float(np.hypot(
                    component_x - center_x,
                    component_y - center_y,
                ))
                if center_distance > maximum_distance:
                    continue

                candidate = (
                    center_distance,
                    -pixel_count,
                    color,
                    pixel_count,
                )
                if best is None or candidate < best:
                    best = candidate

        if best is None:
            return {
                "detected_crop_color": "unknown",
                "detected_crop_state": "unknown",
                "visual_confidence_percent": 0.0,
                "crop_color_pixels": 0,
                "crop_center_offset_pixels": None,
            }

        center_distance, _, color, pixel_count = best
        proximity_score = max(0.0, 1.0 - center_distance / maximum_distance)
        area_reference = max(1.0, height * width * 0.01)
        area_score = min(1.0, pixel_count / area_reference)
        confidence = 100.0 * (0.65 * proximity_score + 0.35 * area_score)
        profile = self.VISUAL_STATE_PROFILES[color]
        return {
            "detected_crop_color": color,
            "detected_crop_state": profile["crop_state"],
            "visual_confidence_percent": round(confidence, 4),
            "crop_color_pixels": pixel_count,
            "crop_center_offset_pixels": round(center_distance, 4),
        }

    def analyze_bytes(self, image_data):
        """Analyze compressed image bytes and return perception metrics."""
        with Image.open(BytesIO(image_data)) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)

        if rgb.shape[0] < 2 or rgb.shape[1] < 2:
            raise ValueError("Crop scan is too small to analyze.")

        red = rgb[..., 0]
        green = rgb[..., 1]
        blue = rgb[..., 2]
        gray = 0.299 * red + 0.587 * green + 0.114 * blue

        # The Unreal sky/background is blue-dominant. Very dark pixels are
        # primarily the vehicle body or deep shadow, so neither contributes
        # to the crop-row texture estimate.
        sky = (blue > red * 1.05) & (blue > green * 1.02)
        usable = (~sky) & (gray > 20)
        usable_count = int(np.count_nonzero(usable))

        if usable_count == 0:
            raise ValueError("Crop scan contains no usable field pixels.")

        lower, upper = np.percentile(gray[usable], [5, 95])
        contrast_range = max(float(upper - lower), 1.0)
        normalized = np.clip(
            (gray - lower) / contrast_range * 255,
            0,
            255
        )

        # Agricultural rows appear approximately vertical in the calibrated
        # camera. Changes down the image measure fine crop structure while
        # minimizing the influence of the long soil/grass boundaries.
        row_change = np.abs(np.diff(normalized, axis=0))
        usable_pairs = usable[1:] & usable[:-1]
        pair_count = int(np.count_nonzero(usable_pairs))
        textured_pairs = int(np.count_nonzero(
            (row_change > self.edge_threshold) & usable_pairs
        ))
        texture_percent = (
            100.0 * textured_pairs / pair_count if pair_count else 0.0
        )
        field_visible_percent = 100.0 * usable_count / usable.size

        visual_detection = self._detect_center_crop(rgb.astype(np.uint8))
        detected_color = visual_detection["detected_crop_color"]
        if detected_color in self.VISUAL_STATE_PROFILES:
            profile = self.VISUAL_STATE_PROFILES[detected_color]
            density_class = profile["density"]
            recommended_task = profile["recommended_task"]
        else:
            # Retain a conservative texture fallback for images that do not
            # contain one of the calibrated simulation colors.
            if texture_percent < self.sparse_threshold:
                density_class = "sparse"
                recommended_task = "planting"
            elif texture_percent < self.dense_threshold:
                density_class = "moderate"
                recommended_task = "watering"
            else:
                density_class = "dense"
                recommended_task = "inspection"

        return {
            "perception_method": self.METHOD_VERSION,
            "field_visible_percent": round(field_visible_percent, 4),
            "crop_texture_percent": round(texture_percent, 4),
            **visual_detection,
            "relative_density_class": density_class,
            "recommended_task": recommended_task,
        }
