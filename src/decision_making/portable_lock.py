"""``fcntl.flock`` on macOS/Linux and an equivalent byte lock on Windows.

Training and cluster scripts take advisory file locks so two workers never run
the same task. ``fcntl`` does not exist on Windows, which made those modules
fail to import there. Use it as a drop-in:

    from decision_making import portable_lock as fcntl
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

AI attribution: written with Claude Code (Dec 2026) for Windows compatibility.
"""
try:
    from fcntl import LOCK_EX, LOCK_NB, flock
except ImportError:  # Windows
    import msvcrt
    import os

    LOCK_EX, LOCK_NB = 2, 4

    def flock(stream, operation):
        """Lock the file's first byte, mimicking fcntl.flock's exclusive lock."""
        fd = stream if isinstance(stream, int) else stream.fileno()
        os.lseek(fd, 0, os.SEEK_SET)
        mode = msvcrt.LK_NBLCK if operation & LOCK_NB else msvcrt.LK_LOCK
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            # Non-blocking callers expect BlockingIOError, as with fcntl
            if operation & LOCK_NB:
                raise BlockingIOError(*exc.args) from exc
            raise

__all__ = ['LOCK_EX', 'LOCK_NB', 'flock']
