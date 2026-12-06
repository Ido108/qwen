"""Render, QA and assembly (design sections 12, 13, 14): from plan/script.json to final/clean.mp4.

What these modules need from a project (backend.director.project.Project): `root` (the project folder), `id`, and
`bump()` (called after every write). Everything else is read from the project files.
"""


class RenderBlocked(RuntimeError):
    """Rendering cannot go on until Ido acts: `reason` is a manifest BlockedReason (disk_space, app_rendering_cloud)."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason
        self.message = message
