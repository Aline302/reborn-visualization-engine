import pygame
import moderngl
import numpy as np


class TitleEngine:

    def __init__(self, ctx, width, height):

        self.ctx = ctx
        self.width = width
        self.height = height

        font = pygame.font.SysFont(
            "Segoe UI",
            56
        )

        small_font = pygame.font.SysFont(
            "Segoe UI",
            18
        )

        title = font.render(
            "R E B O R N",
            True,
            (245, 233, 227)
        )

        subtitle = small_font.render(
            "Where music becomes a world",
            True,
            (165, 160, 175)
        )

        surface = pygame.Surface(
            (640, 140),
            pygame.SRCALPHA
        )

        surface.blit(
            title,
            (
                (640 - title.get_width()) // 2,
                10
            )
        )

        surface.blit(
            subtitle,
            (
                (640 - subtitle.get_width()) // 2,
                90
            )
        )

        self.texture = ctx.texture(
            surface.get_size(),
            4,
            pygame.image.tobytes(
                surface,
                "RGBA",
                True
            )
        )

        self.texture.filter = (
            moderngl.LINEAR,
            moderngl.LINEAR
        )

        self.program = ctx.program(

            vertex_shader="""
                #version 330

                out vec2 uv;

                void main() {

                    vec2 p = vec2(
                        float((gl_VertexID << 1) & 2),
                        float(gl_VertexID & 2)
                    );

                    uv = p;

                    gl_Position = vec4(
                        p * 2.0 - 1.0,
                        0.0,
                        1.0
                    );
                }
            """,

            fragment_shader="""
                #version 330

                uniform sampler2D titleTexture;

                uniform float opacity;

                uniform vec2 center;

                uniform vec2 size;

                in vec2 uv;

                out vec4 fragColor;

                void main() {

                    vec2 local = (
                        uv - center
                    ) / size + 0.5;

                    if (
                        any(lessThan(local, vec2(0.0)))
                        ||
                        any(greaterThan(local, vec2(1.0)))
                    ) {

                        discard;
                    }

                    vec4 color = texture(
                        titleTexture,
                        local
                    );

                    fragColor = vec4(
                        color.rgb,
                        color.a * opacity
                    );
                }
            """
        )

        self.program["titleTexture"].value = 0

        self.program["size"].value = (
            640 / width,
            140 / height
        )

        self.vao = ctx.vertex_array(
            self.program,
            []
        )


    @staticmethod
    def smoothstep(value):

        value = np.clip(value, 0.0, 1.0)

        return value * value * (3.0 - 2.0 * value)


    def render(self, time):

        if time > 4.0:
            return

        fade_in = self.smoothstep(
            time / 1.2
        )

        fade_out = 1.0 - self.smoothstep(
            (time - 2.5) / 1.5
        )

        opacity = fade_in * fade_out

        self.texture.use(location=0)

        self.program["opacity"].value = float(
            opacity
        )

        self.program["center"].value = (
            0.5,
            0.55
        )

        self.ctx.blend_func = (
            moderngl.SRC_ALPHA,
            moderngl.ONE_MINUS_SRC_ALPHA
        )

        self.vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )

        self.ctx.blend_func = (
            moderngl.SRC_ALPHA,
            moderngl.ONE
        )


    def release(self):

        self.vao.release()
        self.program.release()
        self.texture.release()