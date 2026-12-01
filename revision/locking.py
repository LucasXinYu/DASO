"""Advisory controller lock on persistent POSIX storage."""
import fcntl
from pathlib import Path

class WorkLock:
    def __init__(self,root):self.root=Path(root);self.file=None
    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True);self.file=(self.root/'.controller.lock').open('a+')
        try:fcntl.flock(self.file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close();raise RuntimeError('Another controller owns this work directory')
        return self
    def __exit__(self,*args):
        fcntl.flock(self.file.fileno(),fcntl.LOCK_UN);self.file.close()
