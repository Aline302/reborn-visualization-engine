
ASCII_VERTEX_FUNCTIONS = """

float asciiHash(float value) {

    return fract(
        sin(value * 12.9898)
        * 43758.5453
    );
}

"""


ASCII_FRAGMENT_FUNCTIONS = """

float getASCIIAlpha(
    sampler2D atlas,
    vec2 pointCoord,
    float characterIndex
) {

    float columns = 6.0;
    float rows = 2.0;

    float column = mod(
        characterIndex,
        columns
    );

    float row = floor(
        characterIndex / columns
    );

    vec2 uv = vec2(

        (column + pointCoord.x)
        / columns,

        (row + pointCoord.y)
        / rows

    );

    return texture(atlas, uv).a;
}


float getParticleAlpha(vec2 pointCoord) {

    float d = length(
        pointCoord - vec2(0.5)
    );

    float core = exp(
        -d * d * 40.0
    );

    float glow = exp(
        -d * d * 10.0
    );

    float edge = 1.0 - smoothstep(
        0.35,
        0.5,
        d
    );

    return (
        core * 0.75
        + glow * 0.25
    ) * edge;
}


float getMixedAlpha(
    sampler2D atlas,
    vec2 pointCoord,
    float characterIndex,
    float asciiAmount
) {

    float asciiAlpha = getASCIIAlpha(
        atlas,
        pointCoord,
        characterIndex
    );

    float particleAlpha = getParticleAlpha(
        pointCoord
    );

    return mix(
        particleAlpha,
        asciiAlpha,
        clamp(asciiAmount, 0.0, 1.0)
    );
}

"""
