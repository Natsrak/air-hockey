# Embedded TODO

- [ ] Remove the `Y > 307.645 mm` filter in [intercept.py:149](puckIntercept/intercept.py#L149) and distinguish the paddle from the puck.
- [ ] Test that a puck behind the paddle is detected without mistaking the paddle for the puck.
- [ ] Keep resize before HSV in [camera.py:14–16](puckIntercept/camera.py#L14-L16) and [intercept.py:137–142](puckIntercept/intercept.py#L137-L142).
- [ ] Test detection and latency on the Jetson with [benchmark_downsampling.py:65–71](puckIntercept/benchmark_downsampling.py#L65-L71) before integrating changes into interception.
