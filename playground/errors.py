"""Errors that are the caller's to fix. An interface turns them into its own messages."""


class PlaygroundError(Exception):
    """Base class."""


class NotFound(PlaygroundError):
    """No such robot, scene, method or record."""


class Invalid(PlaygroundError):
    """The request makes sense but cannot be carried out, such as a start pose inside a wall."""


class Conflict(PlaygroundError):
    """The state of the record does not allow this."""
