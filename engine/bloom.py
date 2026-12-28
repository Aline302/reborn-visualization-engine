import moderngl


class BloomEngine:

    def __init__(self, ctx, width, height):

        self.ctx = ctx
        self.width = width
        self.height = height


        # ==========================
        # HDR FRAMEBUFFER
        # ==========================

        self.scene = ctx.texture(
            (width, height),
            4,
            dtype="f2"
        )

        self.scene_fbo = ctx.framebuffer(
            color_attachments=[self.scene]
        )


        # ==========================
        # BLOOM TEXTURES
        # ==========================

        size = (
            width // 2,
            height // 2
        )

        self.bright = ctx.texture(
            size, 4, dtype="f2"
        )

        self.blur = ctx.texture(
            size, 4, dtype="f2"
        )

        for texture in (
            self.scene,
            self.bright,
            self.blur
        ):

            texture.filter = (
                moderngl.LINEAR,
                moderngl.LINEAR
            )

            texture.repeat_x = False
            texture.repeat_y = False

        self.bright_fbo = ctx.framebuffer(
            color_attachments=[self.bright]
        )

        self.blur_fbo = ctx.framebuffer(
            color_attachments=[self.blur]
        )


        # ==========================
        # FULLSCREEN VERTEX SHADER
        # ==========================

        vertex_shader = """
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
        """


        # ==========================
        # BRIGHTNESS EXTRACTION
        # ==========================

        self.extract_program = ctx.program(

            vertex_shader=vertex_shader,

            fragment_shader="""
                #version 330

                uniform sampler2D image;

                in vec2 uv;

                out vec4 fragColor;

                void main() {

                    vec3 color = texture(
                        image, uv
                    ).rgb;

                    float brightness = max(
                        color.r,
                        max(color.g, color.b)
                    );

                    float factor = smoothstep(
                        0.35,
                        1.1,
                        brightness
                    );

                    fragColor = vec4(
                        color * factor,
                        1.0
                    );
                }
            """
        )


        # ==========================
        # GAUSSIAN BLUR
        # ==========================

        self.blur_program = ctx.program(

            vertex_shader=vertex_shader,

            fragment_shader="""
                #version 330

                uniform sampler2D image;
                uniform vec2 direction;

                in vec2 uv;

                out vec4 fragColor;

                void main() {

                    vec3 color = texture(
                        image, uv
                    ).rgb * 0.227027;

                    color += texture(
                        image,
                        uv + direction * 1.384615
                    ).rgb * 0.316216;

                    color += texture(
                        image,
                        uv - direction * 1.384615
                    ).rgb * 0.316216;

                    color += texture(
                        image,
                        uv + direction * 3.230769
                    ).rgb * 0.070270;

                    color += texture(
                        image,
                        uv - direction * 3.230769
                    ).rgb * 0.070270;

                    fragColor = vec4(
                        color, 1.0
                    );
                }
            """
        )


        # ==========================
        # FINAL CINEMATIC COMPOSITION
        # ==========================

        self.final_program = ctx.program(

            vertex_shader=vertex_shader,

            fragment_shader="""
                #version 330

                uniform sampler2D sceneTexture;
                uniform sampler2D bloomTexture;

                uniform float strength;
                uniform float warmth;

                in vec2 uv;

                out vec4 fragColor;

                void main() {

                    // Original scene

                    vec3 scene = texture(
                        sceneTexture, uv
                    ).rgb;

                    // Bloom lighting

                    vec3 bloom = texture(
                        bloomTexture, uv
                    ).rgb;

                    vec3 color = (
                        scene + bloom * strength
                    );


                    // =======================
                    // CINEMATIC COLOR GRADING
                    // =======================

                    vec3 coldTint = vec3(
                        0.89,
                        0.96,
                        1.08
                    );

                    vec3 warmTint = vec3(
                        1.045,
                        1.0,
                        0.975
                    );

                    vec3 grading = mix(
                        coldTint,
                        warmTint,
                        clamp(warmth, 0.0, 1.0)
                    );

                    color *= grading;


                    // =======================
                    // SOFT CINEMATIC VIGNETTE
                    // =======================

                    vec2 position = (
                        uv - 0.5
                    ) * 2.0;

                    float vignette = (
                        1.0 - 0.22 * smoothstep(
                            0.45,
                            1.3,
                            length(position)
                        )
                    );

                    color *= vignette;


                    // =======================
                    // COLOR PRESERVATION
                    // =======================

                    float peak = max(
                        color.r,
                        max(color.g, color.b)
                    );

                    color /= max(
                        1.0,
                        0.25 + peak
                    );

                    fragColor = vec4(
                        color, 1.0
                    );
                }
            """
        )


        # ==========================
        # VERTEX ARRAYS
        # ==========================

        self.extract_vao = ctx.vertex_array(
            self.extract_program,
            []
        )

        self.blur_vao = ctx.vertex_array(
            self.blur_program,
            []
        )

        self.final_vao = ctx.vertex_array(
            self.final_program,
            []
        )


        # ==========================
        # TEXTURE UNIFORMS
        # ==========================

        self.extract_program["image"].value = 0

        self.blur_program["image"].value = 0

        self.final_program["sceneTexture"].value = 0

        self.final_program["bloomTexture"].value = 1

        self.final_program["warmth"].value = 0.0


    # ==============================
    # BEGIN HDR RENDERING
    # ==============================

    def begin(self):

        self.scene_fbo.use()

        self.ctx.viewport = (
            0,
            0,
            self.width,
            self.height
        )


    # ==============================
    # BLOOM RENDERING
    # ==============================

    def render(
        self,
        strength=0.30,
        warmth=0.0
    ):

        self.ctx.disable(
            moderngl.BLEND
        )


        # Extract bright particles

        self.bright_fbo.use()

        self.scene.use(location=0)

        self.extract_vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )


        # Horizontal blur

        self.blur_fbo.use()

        self.bright.use(location=0)

        self.blur_program["direction"].value = (
            2.0 / self.width,
            0.0
        )

        self.blur_vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )


        # Vertical blur

        self.bright_fbo.use()

        self.blur.use(location=0)

        self.blur_program["direction"].value = (
            0.0,
            2.0 / self.height
        )

        self.blur_vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )


        # ==========================
        # FINAL COMPOSITION
        # ==========================

        self.ctx.screen.use()

        self.ctx.viewport = (
            0,
            0,
            self.width,
            self.height
        )

        self.scene.use(location=0)

        self.bright.use(location=1)

        self.final_program["strength"].value = (
            float(strength)
        )

        self.final_program["warmth"].value = (
            float(warmth)
        )

        self.final_vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )

        self.ctx.enable(
            moderngl.BLEND
        )


    # ==============================
    # CLEANUP
    # ==============================

    def release(self):

        for resource in (

            self.extract_vao,
            self.blur_vao,
            self.final_vao,

            self.extract_program,
            self.blur_program,
            self.final_program,

            self.scene_fbo,
            self.bright_fbo,
            self.blur_fbo,

            self.scene,
            self.bright,
            self.blur

        ):

            resource.release()