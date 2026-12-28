import moderngl


class SkyEngine:

    def __init__(self, ctx, width, height):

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

                in vec2 uv;

                uniform float time;
                uniform float energy;
                uniform float warmth;
                uniform float opacity;
                uniform float aspect;

                out vec4 fragColor;


                // =======================
                // RANDOM STAR POSITIONS
                // =======================

                float hash(vec2 p) {

                    return fract(
                        sin(dot(
                            p,
                            vec2(127.1, 311.7)
                        )) * 43758.5453
                    );
                }


                // =======================
                // PROCEDURAL STARS
                // =======================

                float starField(
                    vec2 position,
                    float scale,
                    float seed
                ) {

                    vec2 grid = position * scale;

                    vec2 cell = floor(grid);

                    vec2 local = fract(grid);

                    float randomValue = hash(
                        cell + vec2(seed)
                    );

                    vec2 center = vec2(

                        0.2 + 0.6 * hash(
                            cell + vec2(15.7 + seed)
                        ),

                        0.2 + 0.6 * hash(
                            cell + vec2(42.3 + seed)
                        )

                    );

                    float distanceToStar = length(
                        local - center
                    );

                    float core = 1.0 - smoothstep(
                        0.012,
                        0.065,
                        distanceToStar
                    );

                    float glow = exp(

                        -distanceToStar

                        * distanceToStar

                        * 180.0

                    ) * 0.18;

                    float twinkle = (

                        0.55

                        + 0.45 * sin(
                            time * 1.4
                            + randomValue * 30.0
                        )

                    );

                    float mask = step(
                        0.91,
                        randomValue
                    );

                    return (

                        (core + glow)

                        * mask

                        * twinkle

                    );
                }


                // =======================
                // SHOOTING STARS
                // =======================

                float shootingStar(
                    vec2 position,
                    float start,
                    vec2 origin
                ) {

                    float t = (
                        time - start
                    ) / 1.4;

                    if (t < 0.0 || t > 1.0) {

                        return 0.0;
                    }

                    vec2 movement = vec2(
                        0.34,
                        -0.13
                    );

                    vec2 head = (
                        origin + movement * t
                    );

                    vec2 direction = normalize(
                        movement
                    );

                    vec2 delta = position - head;

                    float along = dot(
                        delta,
                        direction
                    );

                    vec2 nearest = direction * clamp(
                        along,
                        -0.11,
                        0.0
                    );

                    float d = length(
                        delta - nearest
                    );

                    float trail = exp(
                        -d * d * 100000.0
                    );

                    return trail * sin(
                        t * 3.14159265
                    );
                }


                // =======================
                // SKY COMPOSITION
                // =======================

                void main() {

                    vec2 position = vec2(
                        uv.x * aspect,
                        uv.y
                    );

                    float stars = starField(
                        position,
                        29.0,
                        2.0
                    );

                    stars += starField(
                        position,
                        43.0,
                        18.0
                    ) * 0.45;

                    float skyMask = smoothstep(
                        0.12,
                        0.65,
                        uv.y
                    );

                    float reveal = smoothstep(
                        0.0,
                        8.0,
                        time
                    );

                    float warm = clamp(
                        warmth,
                        0.0,
                        1.0
                    );

                    vec3 color = mix(

                        vec3(0.45, 0.58, 0.85),

                        vec3(0.95, 0.78, 0.68),

                        warm

                    );

                    float shooting = 0.0;

                    shooting += shootingStar(
                        position,
                        12.0,
                        vec2(0.15, 0.88)
                    );

                    shooting += shootingStar(
                        position,
                        24.0,
                        vec2(0.65, 0.94)
                    );

                    shooting += shootingStar(
                        position,
                        35.0,
                        vec2(0.95, 0.85)
                    );

                    float intensity = (

                        stars * 0.42

                        + shooting * 0.35

                    );

                    intensity *= (

                        skyMask

                        * (1.0 + energy * 0.4)

                    );


                    // =======================
                    // SOFT AURORA
                    // =======================

                    float ribbonY = (

                        0.76

                        + 0.07 * sin(
                            position.x * 3.2
                            + time * 0.11
                        )

                        + 0.025 * sin(
                            position.x * 7.0
                            - time * 0.15
                        )

                    );

                    float a = (
                        uv.y - ribbonY
                    ) / 0.075;

                    float band = exp(
                        -a * a
                    );

                    float ribbonY2 = (

                        0.89

                        + 0.045 * sin(
                            position.x * 4.0
                            - time * 0.09
                        )

                    );

                    float b = (
                        uv.y - ribbonY2
                    ) / 0.045;

                    float band2 = exp(
                        -b * b
                    );

                    float edge = sin(
                        clamp(uv.x, 0.0, 1.0)
                        * 3.14159265
                    );

                    vec3 auroraColor = mix(

                        vec3(0.18, 0.26, 0.52),

                        vec3(0.48, 0.22, 0.37),

                        warm

                    );

                    vec3 aurora = auroraColor * (

                        band * 0.045

                        + band2 * 0.022

                    );

                    aurora *= (

                        edge

                        * (0.85 + energy * 0.2)

                    );

                    vec3 result = (

                        color * intensity

                        + aurora

                    ) * reveal * opacity;

                    fragColor = vec4(
                        result,
                        1.0
                    );
                }
            """
        )

        self.program["aspect"].value = (
            width / height
        )

        self.vao = ctx.vertex_array(
            self.program,
            []
        )


    # ==========================
    # RENDER SKY
    # ==========================

    def render(
        self,
        time,
        energy=0.0,
        warmth=0.0,
        opacity=1.0
    ):

        self.program["time"].value = float(time)

        self.program["energy"].value = float(energy)

        self.program["warmth"].value = float(warmth)

        self.program["opacity"].value = float(opacity)

        self.vao.render(
            mode=moderngl.TRIANGLES,
            vertices=3
        )


    # ==========================
    # CLEANUP
    # ==========================

    def release(self):

        self.vao.release()

        self.program.release()