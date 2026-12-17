---
title: Ooblex
---

# Ooblex

Run a Python function on live video. Send a camera from a browser or Raspberry Ninja, process it on a computer you choose, and open the result in OBS or another browser.

```python
from ooblex import VideoProcessor

def mirror(frame):
    return frame[:, ::-1]

VideoProcessor("camera", "mirrored", mirror).run()
```

[Install Ooblex and try the camera demo](https://github.com/ooblex/ooblex#quick-start)
