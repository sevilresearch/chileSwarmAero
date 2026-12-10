from io import BytesIO

from PIL import Image, ImageDraw, ImageFont, ImageOps


TASK_COLORS = {
    "inspection": (70, 230, 105),
    "watering": (65, 155, 255),
    "planting": (255, 174, 55),
}


def _font(size, bold=False):
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold else
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except (OSError, ValueError):
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_camera_preview(
        image_data,
        vehicle_name,
        row,
        col,
        task_type,
        analysis,
        panel_size=(360, 320),
):
    """Create one labeled dashboard panel from a compressed camera image."""
    width, height = panel_size
    header_height = 66
    footer_height = 66
    camera_height = height - header_height - footer_height
    assigned_task_color = TASK_COLORS.get(task_type, (220, 220, 220))

    with Image.open(BytesIO(image_data)) as source:
        camera_image = source.convert("RGB")
    camera_image = ImageOps.contain(
        camera_image,
        (width - 8, camera_height - 8),
        Image.Resampling.LANCZOS,
    )

    panel = Image.new("RGB", panel_size, (14, 19, 26))
    camera_x = (width - camera_image.width) // 2
    camera_y = header_height + (camera_height - camera_image.height) // 2
    panel.paste(camera_image, (camera_x, camera_y))

    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, width, header_height), fill=(18, 25, 35))
    draw.rectangle(
        (0, height - footer_height, width, height),
        fill=(18, 25, 35),
    )

    title_font = _font(22, bold=True)
    body_font = _font(15)
    small_font = _font(13)
    draw.text(
        (12, 7),
        f"{vehicle_name.upper()}  |  R{row + 1} S{col + 1}",
        fill=(245, 248, 252),
        font=title_font,
    )
    draw.text(
        (12, 39),
        f"ASSIGNED TASK: {task_type.upper()}",
        fill=assigned_task_color,
        font=body_font,
    )

    texture = float(analysis.get("crop_texture_percent", 0.0))
    detected_color = str(analysis.get("detected_crop_color", "unknown"))
    detected_state = str(analysis.get("detected_crop_state", "unknown"))
    confidence = float(analysis.get("visual_confidence_percent", 0.0))
    density = str(analysis.get("relative_density_class", "unknown"))
    recommendation = str(analysis.get("recommended_task", "unknown"))
    recommendation_color = TASK_COLORS.get(
        recommendation,
        (220, 220, 220),
    )
    draw.text(
        (12, height - footer_height + 4),
        f"Visual: {detected_color.upper()} / {detected_state.upper()}  "
        f"({confidence:.0f}%)",
        fill=(235, 238, 242),
        font=small_font,
    )
    draw.text(
        (12, height - footer_height + 23),
        f"Density: {density.upper()}  |  Texture: {texture:.2f}%",
        fill=(205, 212, 222),
        font=small_font,
    )
    draw.text(
        (12, height - footer_height + 42),
        f"Camera recommends: {recommendation.upper()}",
        fill=recommendation_color,
        font=small_font,
    )
    # Draw the task-colored frame last so it remains visible around the
    # header, camera image, and analysis footer.
    draw.rectangle(
        (0, 0, width - 1, height - 1),
        outline=recommendation_color,
        width=4,
    )
    return panel


def render_waiting_panel(vehicle_name, panel_size=(360, 320)):
    panel = Image.new("RGB", panel_size, (14, 19, 26))
    draw = ImageDraw.Draw(panel)
    draw.rectangle(
        (0, 0, panel_size[0] - 1, panel_size[1] - 1),
        outline=(75, 86, 102),
        width=3,
    )
    draw.text(
        (18, 18),
        vehicle_name.upper(),
        fill=(235, 238, 242),
        font=_font(22, bold=True),
    )
    draw.text(
        (18, 58),
        "Waiting for downward-camera scan...",
        fill=(155, 166, 182),
        font=_font(15),
    )
    return panel


class CameraPreviewDashboard:
    """Non-blocking Tk dashboard showing the latest scan from each UAV."""

    def __init__(
            self,
            vehicle_names,
            panel_size=(360, 320),
            topmost=True,
    ):
        import tkinter as tk
        from PIL import ImageTk

        self._tk = tk
        self._image_tk = ImageTk
        self.panel_size = panel_size
        self.closed = False
        self.root = tk.Tk()
        self.root.title("Live Downward UAV Camera Feeds")
        self.root.configure(background="#0e131a")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if topmost:
            try:
                self.root.attributes("-topmost", True)
            except tk.TclError:
                pass

        self.labels = {}
        self.photos = {}
        self.panels = {}
        for column, vehicle_name in enumerate(vehicle_names):
            label = tk.Label(
                self.root,
                background="#0e131a",
                borderwidth=0,
                highlightthickness=0,
            )
            label.grid(row=0, column=column, padx=4, pady=4)
            self.labels[vehicle_name] = label
            self._set_panel(
                vehicle_name,
                render_waiting_panel(vehicle_name, panel_size),
            )

        total_width = len(vehicle_names) * (panel_size[0] + 8)
        total_height = panel_size[1] + 8
        self.root.geometry(f"{total_width}x{total_height}+20+80")
        self.root.update_idletasks()
        self.root.update()

    def _set_panel(self, vehicle_name, panel):
        photo = self._image_tk.PhotoImage(panel)
        self.panels[vehicle_name] = panel.copy()
        self.photos[vehicle_name] = photo
        self.labels[vehicle_name].configure(image=photo)

    def update(
            self,
            image_data,
            vehicle_name,
            row,
            col,
            task_type,
            analysis,
    ):
        if self.closed:
            return
        panel = render_camera_preview(
            image_data,
            vehicle_name,
            row,
            col,
            task_type,
            analysis,
            panel_size=self.panel_size,
        )
        try:
            self._set_panel(vehicle_name, panel)
            self.root.update_idletasks()
            self.root.update()
        except self._tk.TclError:
            self.closed = True

    def mark_failed(self, vehicle_name):
        """Keep the last camera frame visible and clearly mark UAV failure."""
        if self.closed or vehicle_name not in self.labels:
            return
        panel = self.panels.get(
            vehicle_name,
            render_waiting_panel(vehicle_name, self.panel_size),
        ).convert("RGBA")
        overlay = Image.new("RGBA", panel.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        middle = panel.height // 2
        draw.rectangle(
            (0, middle - 42, panel.width, middle + 42),
            fill=(120, 10, 18, 225),
        )
        panel = Image.alpha_composite(panel, overlay).convert("RGB")
        draw = ImageDraw.Draw(panel)
        draw.text(
            (18, middle - 34),
            "FAILED UAV",
            fill=(255, 245, 245),
            font=_font(25, bold=True),
        )
        draw.text(
            (18, middle + 2),
            "GROUNDED  |  DISARMED",
            fill=(255, 205, 205),
            font=_font(16, bold=True),
        )
        draw.rectangle(
            (0, 0, panel.width - 1, panel.height - 1),
            outline=(245, 55, 65),
            width=5,
        )
        try:
            self._set_panel(vehicle_name, panel)
            self.root.update_idletasks()
            self.root.update()
        except self._tk.TclError:
            self.closed = True

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.root.destroy()
        except self._tk.TclError:
            pass
