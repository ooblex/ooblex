"""Low-light enhancement on a headless OpenGL device."""

import logging
import sys
from threading import local

import moderngl
import numpy as np

VERTEX = """
#version 330
void main() {
    vec2 vertices[3] = vec2[3](vec2(-1,-1), vec2(3,-1), vec2(-1,3));
    gl_Position = vec4(vertices[gl_VertexID], 0, 1);
}
"""

FRAGMENT = """
#version 330
uniform sampler2D camera, history;
uniform bool first;
layout(location=0) out vec3 display;
layout(location=1) out vec3 filtered;

void main() {
    vec2 stepUV = 1.0 / textureSize(camera, 0);
    vec2 uv = gl_FragCoord.xy * stepUV;
    vec3 center = texture(camera, uv).rgb;

    // Smooth similar neighbors without bleeding across high-contrast edges.
    vec3 total = vec3(0);
    float weights = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            vec3 neighbor = texture(camera, uv + vec2(x,y) * stepUV).rgb;
            vec3 diff = center - neighbor;
            float w = exp(-0.25 * float(x*x + y*y) - 55.0 * dot(diff, diff));
            total += neighbor * w;
            weights += w;
        }
    }
    vec3 current = total / weights;
    vec3 old = texture(history, uv).rgb;
    // Accumulate static detail, discarding history on motion or scene changes.
    float motion = smoothstep(0.03, 0.13, length(current - old));
    filtered = first ? current : mix(old, current, 0.25 + 0.75 * motion);
    // Lift shadows after denoising and roll off toward white.
    display = 4.0 * filtered / (1.0 + 3.0 * filtered);
}
"""


class Night(local):
    """Keep the OpenGL context and frame history local to each processing thread."""

    def __init__(self):
        self.ctx = None
        self.size = None

    def _setup(self, size):
        if self.ctx is None:
            options = {"backend": "egl"} if sys.platform.startswith("linux") else {}
            self.ctx = moderngl.create_standalone_context(require=330, **options)
            logging.getLogger("ooblex").info("OpenGL device: %s", self.ctx.info["GL_RENDERER"])
            self.program = self.ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
            self.program["history"] = 1
            self.triangle = self.ctx.vertex_array(self.program, [])
        else:
            for obj in (*self.buffers, *self.history, self.camera, self.display):
                obj.release()
        self.size = size
        self.camera = self.ctx.texture(size, 3)
        self.camera.repeat_x = self.camera.repeat_y = False
        self.display = self.ctx.texture(size, 3)
        self.history = [self.ctx.texture(size, 3, dtype="f2") for _ in range(2)]
        self.buffers = [self.ctx.framebuffer([self.display, tex]) for tex in self.history]
        self.index = 0
        self.program["first"] = True

    def __call__(self, frame):
        height, width, _ = frame.shape
        if self.size != (width, height):
            self._setup((width, height))
        self.camera.write(np.ascontiguousarray(frame))
        self.camera.use(0)
        self.history[1 - self.index].use(1)
        self.buffers[self.index].use()
        self.triangle.render(vertices=3)
        self.index = 1 - self.index
        self.program["first"] = False
        return np.frombuffer(self.display.read(), np.uint8).reshape(frame.shape)
