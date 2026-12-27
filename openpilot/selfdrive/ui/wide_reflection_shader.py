"""C3X wide display overlay. Uses the existing external camera texture without modifying it."""
from pathlib import Path

from .wide_reflection import FILENAME, frame_levels, load_profile, sensor_signature

PROFILE = Path("/data/yolop-project") / FILENAME

FRAGMENT_SHADER = """
    #version 300 es
    #extension GL_OES_EGL_image_external_essl3 : require
    precision highp float;
    in vec2 fragTexCoord;
    uniform samplerExternalOES texture0;
    uniform sampler2D ventMask;
    uniform vec3 levels;
    out vec4 fragColor;
    void main() {
      vec4 color = texture(texture0, fragTexCoord);
      vec2 uv = (fragTexCoord * vec2(1928.0, 1208.0) - vec2(96.0, 448.0)) / vec2(1696.0, 360.0);
      if (all(greaterThanEqual(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0)))) {
        vec4 pattern = texture(ventMask, uv);
        float y = dot(color.rgb, vec3(0.299, 0.587, 0.114));
        float attenuation = pattern.r * levels.x + mix(pattern.g, pattern.b, levels.z) * levels.y;
        float limit = 0.77 * max(y - 12.0 / 255.0, 0.0);
        vec3 base = mix(color.rgb, vec3(y), pattern.a * levels.y);
        color.rgb = max(vec3(0.0), base - min(attenuation, limit));
      }
      fragColor = vec4(pow(color.rgb, vec3(1.0 / 1.28)), color.a);
    }
"""


class WideShader:
    def __init__(self, rl, vertex, path=PROFILE):
        self.rl = rl
        self.shader = self.texture = None
        self.ready = False
        profile = load_profile(path)
        if profile is None:
            return
        self.signature = sensor_signature(profile)
        try:
            # Match precision across both shaders for subpixel texture coordinates.
            vertex = vertex.replace("precision mediump float;", "precision highp float;")
            shader = rl.load_shader_from_memory(vertex, FRAGMENT_SHADER)
            if not shader.id or shader.id == rl.rl_get_shader_id_default():
                return
            self.shader = shader
            self.mask_loc = rl.get_shader_location(shader, "ventMask")
            self.level_loc = rl.get_shader_location(shader, "levels")
            if min(self.mask_loc, self.level_loc) < 0:
                self.close()
                return
            # The CPU buffer belongs to numpy. Only the GPU texture belongs to raylib.
            buffer = rl.ffi.from_buffer(profile)
            image = rl.Image(rl.ffi.cast("void *", buffer), 1696, 360, 1,
                             rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
            self.texture = rl.load_texture_from_image(image)
            if not self.texture.id:
                self.close()
                return
            rl.set_texture_filter(self.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
            self.ready = True
        except Exception:
            self.close()
            raise

    def begin(self, frame):
        if not self.ready:
            return False
        levels = frame_levels(frame, self.signature)
        if levels is None:
            return False
        rl = self.rl
        values = rl.ffi.new("float[3]", levels)
        rl.begin_shader_mode(self.shader)
        try:
            rl.set_shader_value_texture(self.shader, self.mask_loc, self.texture)
            rl.set_shader_value(self.shader, self.level_loc, values, rl.ShaderUniformDataType.SHADER_UNIFORM_VEC3)
        except Exception:
            rl.end_shader_mode()
            raise
        return True

    def close(self):
        self.ready = False
        if self.texture is not None and self.texture.id:
            self.rl.unload_texture(self.texture)
        if self.shader is not None and self.shader.id:
            self.rl.unload_shader(self.shader)
        self.texture = self.shader = None
