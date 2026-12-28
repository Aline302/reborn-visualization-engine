import pygame
import moderngl
import numpy as np
import argparse
import librosa
from engine.titles import TitleEngine
from datetime import datetime
from engine.timeline import AdaptiveTimeline
from pathlib import Path
from engine.bloom import BloomEngine
from engine.world import WorldGenerator
from engine.tree import TreeGenerator
from engine.materials import Materials
from engine.flowers import FlowerGenerator
from engine.audio import AudioEngine
from engine.animation import AnimationEngine
from engine.camera import CameraEngine
from engine.gestures import GestureEngine
from engine.effects import EffectsEngine
from engine.formation import FormationEngine
from engine.materialization import MaterializationEngine
from engine.connection import ConnectionEngine
from engine.dance import DanceEngine
from engine.dance_rig import DanceRig
from engine.petals import PetalEngine
from engine.ascii_renderer import ASCIIRenderer
from engine.beat_sync import BeatSync
from engine.video_export import VideoExporter
from engine.sky import SkyEngine
from engine.memories import MemoryEngine
from engine.ascii_shader import (
    ASCII_VERTEX_FUNCTIONS,
    ASCII_FRAGMENT_FUNCTIONS
)


# ==============================
# INITIALIZATION
# ==============================

pygame.init()
pygame.mixer.init()

parser = argparse.ArgumentParser()

parser.add_argument(
    "--music",
    default="assets/music/habibi.mp3"
)

parser.add_argument(
    "--export",
    action="store_true",
    help="Export a silent HD video at 30 FPS"
)

args = parser.parse_args()

MUSIC_PATH = str(
    Path(args.music).resolve()
)

audio_engine = AudioEngine(MUSIC_PATH)
audio_engine.summary()
beat_sync = BeatSync(
    MUSIC_PATH,
    beat_times=getattr(
        audio_engine,
        "beat_times",
        None
    )
)

pygame.mixer.music.load(MUSIC_PATH)

animation = AnimationEngine()
duration = librosa.get_duration(
    path=MUSIC_PATH
)

is_demo = (
    Path(MUSIC_PATH).resolve()
    ==
    Path("assets/music/habibi.mp3").resolve()
)

timeline = AdaptiveTimeline(
    audio_engine,
    duration,
    story_end=animation.finale_end,
    demo=is_demo
)
camera = CameraEngine()
gestures = GestureEngine()
effects = EffectsEngine()
formation = FormationEngine()
materialization = MaterializationEngine()
connection = ConnectionEngine()
dance = DanceEngine()
petals_engine = PetalEngine()
memories_engine = MemoryEngine()


# ==============================
# WINDOW
# ==============================

pygame.display.gl_set_attribute(
    pygame.GL_CONTEXT_MAJOR_VERSION, 3
)

pygame.display.gl_set_attribute(
    pygame.GL_CONTEXT_MINOR_VERSION, 3
)

pygame.display.gl_set_attribute(
    pygame.GL_CONTEXT_PROFILE_MASK,
    pygame.GL_CONTEXT_PROFILE_CORE
)

WIDTH, HEIGHT = 1280, 720

pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.OPENGL | pygame.DOUBLEBUF
)

pygame.display.set_caption(
    "REBORN | Where Music Becomes a World"
)

ctx = moderngl.create_context()

ctx.enable(moderngl.BLEND)
ctx.enable(moderngl.PROGRAM_POINT_SIZE)

ctx.blend_func = (
    moderngl.SRC_ALPHA,
    moderngl.ONE
)

bloom_engine = BloomEngine(ctx, WIDTH, HEIGHT)
sky_engine = SkyEngine(ctx, WIDTH, HEIGHT)
title_engine = TitleEngine(ctx, WIDTH, HEIGHT)
ascii_renderer = ASCIIRenderer(ctx)


# ==============================
# COLORS
# ==============================

TERRAIN_COLOR = (0.38, 0.35, 0.34)
BASE_COLOR = (0.20, 0.18, 0.19)
TREE_COLOR = (0.83, 0.75, 0.64)
FLOWER_COLOR = (0.95, 0.62, 0.76)
CHARACTER_COLOR = (1.0, 0.95, 0.87)


# ==============================
# WORLD GENERATION
# ==============================

world = WorldGenerator(seed=42)
tree = TreeGenerator(seed=24)

terrain_original = world.generate_island()
base_original = world.generate_base()
tree_original = tree.generate_tree()

formation.register("terrain", terrain_original, 0.8)
formation.register("base", base_original, 0.6)
formation.register("tree", tree_original, 0.7)

terrain = Materials.apply(
    terrain_original, TERRAIN_COLOR
)

base = Materials.apply(
    base_original, BASE_COLOR
)

tree_points = Materials.apply(
    tree_original, TREE_COLOR
)


# ==============================
# FLOWERS
# ==============================

flower_generator = FlowerGenerator(seed=18)

tree_flowers = Materials.apply(
    flower_generator.generate_tree_flowers(tree.tips),
    FLOWER_COLOR
)

ground_flowers = Materials.apply(
    flower_generator.generate_ground_flowers(),
    FLOWER_COLOR
)
# Cinematic flower cascade

distance = np.sqrt(
    ground_flowers[:, 0] ** 2
    + (ground_flowers[:, 2] - 0.65) ** 2
)

bloom_order = np.argsort(distance)

ground_flowers = np.ascontiguousarray(
    ground_flowers[bloom_order],
    dtype="f4"
)

rng = np.random.default_rng(90)

flower_x = -0.25
flower_z = 0.85

flower_y = animation.ground_height(
    flower_x, flower_z
)

flower_center = np.array([
    flower_x,
    flower_y + 0.10,
    flower_z
])

stem = np.column_stack((
    np.full(120, flower_x),
    np.linspace(flower_y, flower_y + 0.09, 120),
    np.full(120, flower_z)
))

first_petals = []

for i in range(5):

    angle = i * 2 * np.pi / 5

    center = np.array([
        flower_x + np.cos(angle) * 0.025,
        flower_y + 0.10,
        flower_z + np.sin(angle) * 0.025
    ])

    first_petals.append(
        center + rng.normal(0, 0.012, (100, 3))
    )

first_flower = Materials.apply(
    np.concatenate([stem] + first_petals),
    FLOWER_COLOR
)


# ==============================
# CHARACTERS
# ==============================

character_generator = DanceRig(seed=35)

female_original = character_generator.generate_female()
male_original = character_generator.generate_male()

formation.register(
    "female", female_original, 0.65
)

materialization.register(
    "male", male_original
)

female_particles = Materials.apply(
    female_original, CHARACTER_COLOR
)

male_particles = Materials.apply(
    male_original, CHARACTER_COLOR
)


# ==============================
# GPU BUFFERS
# ==============================

terrain_vbo = ctx.buffer(
    terrain.tobytes(), dynamic=True
)

base_vbo = ctx.buffer(
    base.tobytes(), dynamic=True
)

tree_vbo = ctx.buffer(
    tree_points.tobytes(), dynamic=True
)

tree_flower_vbo = ctx.buffer(
    tree_flowers.tobytes()
)

ground_flower_vbo = ctx.buffer(
    ground_flowers.tobytes()
)

first_flower_vbo = ctx.buffer(
    first_flower.tobytes()
)

female_vbo = ctx.buffer(
    female_particles.tobytes(), dynamic=True
)

male_vbo = ctx.buffer(
    male_particles.tobytes(), dynamic=True
)

effects_vbo = ctx.buffer(
    reserve=effects.count * 6 * 4,
    dynamic=True
)

petals_vbo = ctx.buffer(
    reserve=(
        petals_engine.count
        * petals_engine.points_per_petal
        * 6 * 4
    ),
    dynamic=True
)


memories_vbo = ctx.buffer(
    reserve=memories_engine.count * 6 * 4,
    dynamic=True
)


# ==============================
# VERTEX SHADER
# ==============================

vertex_shader = """
#version 330

in vec3 in_position;
in vec3 in_color;

uniform float time;
uniform float aspect;

uniform float energy;
uniform float bass;
uniform float mid;
uniform float treble;

uniform float is_character;
uniform float is_flower;
uniform float is_effect;
uniform float is_ground;
uniform float is_tree;
uniform float is_materializing;
uniform float is_petal;

uniform float opacity;
uniform float warmth;
uniform float ascii_amount;

uniform float rebirth;
uniform float ground_light;
uniform float flower_glow;
uniform float tree_light;

uniform float camera_angle;
uniform float camera_zoom;
uniform vec3 camera_target;

out vec3 particleColor;
out float brightness;
out float glowStrength;

flat out float characterIndex;
flat out float particleAscii;

""" + ASCII_VERTEX_FUNCTIONS + """

void main() {

    vec3 p = in_position;

    // Audio-reactive environment

    if (is_effect < 0.5 && is_petal < 0.5) {

        if (is_character < 0.5) {

            p.y += sin(p.x * 8.0 + time * 3.0)
                   * bass * 0.025;

            p.x += sin(time * 2.0 + p.z * 5.0)
                   * mid * 0.012;

        } else {

            p.y += sin(time * 1.5)
                   * 0.003
                   * smoothstep(0.1, 0.6, p.y);
        }
    }

    // Cinematic camera

    vec3 q = p - camera_target;

    float c = cos(camera_angle);
    float s = sin(camera_angle);

    float x = q.x * c - q.z * s;
    float z = q.x * s + q.z * c;

    float y = q.y * 0.85 - z * 0.48;
    float depth = q.y * 0.48 + z * 0.85;

    float perspective = camera_zoom
                      / max(2.0, 6.5 + depth);

    gl_Position = vec4(
        x * perspective / aspect,
        y * perspective,
        0.0,
        1.0
    );

    float pulse = sin(
        time * 2.0 + p.x * 6.0 + p.z * 4.0
    );

    float sparkle = sin(
        time * 8.0 + p.x * 25.0 + p.z * 20.0
    );

    float pointSize;

    glowStrength = 0.0;

    if (is_effect > 0.5) {

        pointSize = (4.5 + energy * 2.5)
                    * perspective;

        brightness = 0.85
                   + sparkle * 0.15
                   + energy * 0.25;

        glowStrength = 0.8;

    } else if (is_character > 0.5) {

        pointSize = (1.8 + energy * 0.5)
                    * perspective;

        brightness = 0.60
                   + energy * 0.12
                   + sparkle * 0.05;

        glowStrength = rebirth * 0.15;

    } else {

        pointSize = (2.5 + energy * 1.2)
                    * perspective;

        brightness = 0.40
                   + pulse * 0.08
                   + energy * 0.25
                   + sparkle * treble * 0.15;
    }

    // Grayscale to warm colors

    float gray = dot(
        in_color,
        vec3(0.299, 0.587, 0.114)
    );

    particleColor = mix(
        vec3(gray),
        in_color,
        warmth
    );

    // Golden ground

    if (is_ground > 0.5) {

        vec3 gold = vec3(1.0, 0.76, 0.43);

        float distanceFromCouple = length(
            p.xz - vec2(0.0, 0.65)
        );

        float falloff = exp(
            -distanceFromCouple * 1.6
        );

        float waveTime = time - 45.0
               - distanceFromCouple * 1.4;

float wave = (waveTime - 0.4) / 0.65;

float heartbeat = exp(-wave * wave)
                * smoothstep(45.0, 45.2, time);

float localLight = clamp(
    ground_light * falloff
    + heartbeat * 0.35,
    0.0, 1.0
);

        particleColor = mix(
            vec3(gray * 0.55),
            gold,
            localLight
        );

        brightness = 0.12
                   + localLight
                   * (0.85 + 0.15 * pulse)
                   * (1.15 + energy * 0.35);

        pointSize *= 0.8 + localLight * 0.9;

        glowStrength = localLight * 0.65;
    }

    // Tree illumination

    if (is_tree > 0.5) {

        particleColor = mix(
            particleColor,
            vec3(1.0, 0.88, 0.68),
            tree_light * 0.75
        );

        brightness *= 1.25 + tree_light * 0.65;

        pointSize *= 1.1 + tree_light * 0.25;

        glowStrength = tree_light * 0.4;
    }

    // Pink flowers

    if (is_flower > 0.5) {

        particleColor = mix(
            vec3(1.0, 0.24, 0.48),
            vec3(0.95, 0.38, 0.60),
            0.5 + sparkle * 0.15
        );

        brightness = (0.28 + flower_glow * 0.16)
                   * (0.9 + sparkle * 0.1);

        brightness += energy * 0.06;

        pointSize = (1.5 + flower_glow * 0.6)
                    * perspective;

        glowStrength = 0.12 + flower_glow * 0.18;
    }

    if (is_effect > 0.5) {

        particleColor = in_color;
    }

    // Male materialization

    if (is_materializing > 0.0) {

        particleColor = mix(
            particleColor,
            in_color,
            is_materializing
        );

        brightness += is_materializing
                    * (0.15 + sparkle * 0.10);

        pointSize *= 1.0 + is_materializing * 0.6;

        glowStrength += is_materializing * 0.35;
    }

    // Floating petals

    if (is_petal > 0.5) {

        particleColor = in_color;

        brightness = 0.32 + energy * 0.10;

        pointSize = 2.2 * perspective;

        glowStrength = 0.08;
    }

    // ASCII transition

    float randomValue = asciiHash(
        float(gl_VertexID) + 1.0
    );

    characterIndex = floor(randomValue * 12.0);

    float asciiMask = step(
        0.94,
        asciiHash(float(gl_VertexID) + 173.0)
    );

    particleAscii = ascii_amount * asciiMask;

    gl_PointSize = max(
        1.0,
        mix(
            pointSize,
            10.0 + randomValue * 4.0,
            particleAscii
        )
    );

    particleColor = mix(
        particleColor,
        vec3(0.85, 0.87, 0.92),
        particleAscii
    );

    brightness *= opacity;
}
"""


# ==============================
# FRAGMENT SHADER
# ==============================

fragment_shader = """
#version 330

in vec3 particleColor;
in float brightness;
in float glowStrength;

flat in float characterIndex;
flat in float particleAscii;

uniform sampler2D ascii_atlas;

out vec4 fragColor;

""" + ASCII_FRAGMENT_FUNCTIONS + """

void main() {

    float alpha = getMixedAlpha(
        ascii_atlas,
        gl_PointCoord,
        characterIndex,
        particleAscii
    );

    float d = length(
        gl_PointCoord - vec2(0.5)
    );

    float halo = exp(-d * d * 12.0);

    halo *= 1.0 - smoothstep(0.35, 0.5, d);

    float finalAlpha = alpha
                     + halo * glowStrength
                     * (1.0 - particleAscii);

    fragColor = vec4(
        particleColor,
        clamp(finalAlpha * brightness, 0.0, 1.0)
    );
}
"""

program = ctx.program(
    vertex_shader=vertex_shader,
    fragment_shader=fragment_shader
)

ascii_renderer.bind(location=0)

program["ascii_atlas"].value = 0
program["aspect"].value = WIDTH / HEIGHT


# ==============================
# VERTEX ARRAYS
# ==============================

def create_vao(buffer):

    return ctx.vertex_array(
        program,
        [
            (
                buffer,
                "3f 3f",
                "in_position",
                "in_color"
            )
        ]
    )


terrain_vao = create_vao(terrain_vbo)
base_vao = create_vao(base_vbo)
tree_vao = create_vao(tree_vbo)

tree_flower_vao = create_vao(tree_flower_vbo)
ground_flower_vao = create_vao(ground_flower_vbo)
first_flower_vao = create_vao(first_flower_vbo)

female_vao = create_vao(female_vbo)
male_vao = create_vao(male_vbo)

effects_vao = create_vao(effects_vbo)
petals_vao = create_vao(petals_vbo)
memories_vao = create_vao(memories_vbo)


# ==============================
# RENDER HELPER
# ==============================

def render_particles(
    vao,
    opacity=1.0,
    ascii_amount=0.0,
    character=False,
    flower=False,
    effect=False,
    ground=False,
    tree=False,
    petal=False,
    materializing=0.0,
    vertices=None
):

    if opacity <= 0 or vertices == 0:
        return

    uniforms = {
        "opacity": opacity,
        "ascii_amount": ascii_amount,
        "is_character": character,
        "is_flower": flower,
        "is_effect": effect,
        "is_ground": ground,
        "is_tree": tree,
        "is_petal": petal,
        "is_materializing": materializing
    }

    for key, value in uniforms.items():

        program[key].value = float(value)

    if vertices is None:

        vao.render(moderngl.POINTS)

    else:

        vao.render(
            mode=moderngl.POINTS,
            vertices=vertices
        )


# ==============================
# COORDINATE HELPERS
# ==============================

def get_character_origin(state, name):

    x = state[name + "_x"]
    z = state[name + "_z"]
    bob = state[name + "_bob"]

    return np.array([
        x,
        animation.ground_height(x, z) + bob,
        z
    ], dtype="f4")


def transform_character(points, state, name):

    return animation.transform_character(
        points,
        state[name + "_x"],
        state[name + "_z"],
        state[name + "_angle"],
        state[name + "_bob"]
    )


def local_to_world(point, state, name):

    return transform_character(
        np.asarray(point, dtype="f4").reshape(1, 3),
        state,
        name
    )[0]


def world_to_local(point, state, name):

    return connection.world_to_local(
        point,
        get_character_origin(state, name),
        state[name + "_angle"]
    )


def get_shoulder_world(state, dance_state, name, side):

    shoulder, elbow, wrist = (
        character_generator.get_arm_joints(
            name, side
        )
    )

    reach = (
        np.linalg.norm(elbow - shoulder)
        + np.linalg.norm(wrist - elbow)
    )

    shoulder = character_generator.pose_upper_body(
        shoulder.reshape(1, 3),
        dance_state[name + "_sway"],
        dance_state.get(name + "_pitch", 0.0)
    )[0]

    return local_to_world(
        shoulder,
        state,
        name
    ), reach

def get_shared_dance_target(
    state,
    dance_state,
    time
):

    female_origin = get_character_origin(
        state, "female"
    )

    male_origin = get_character_origin(
        state, "male"
    )


    # ==========================
    # NORMAL DANCE HAND POSITION
    # ==========================

    target = connection.get_target(
        female_origin,
        male_origin,
        time
    ).astype(float)

    axis = (
        male_origin - female_origin
    ).astype(float)

    axis[1] = 0.0

    axis /= max(
        np.linalg.norm(axis),
        1e-8
    )

    lateral = np.array([
        axis[2],
        0.0,
        -axis[0]
    ])

    target += (
        lateral
        * 0.055
        * dance_state["close_hold"]
    )


    # ==========================
    # HAND POSITION DURING TWIRL
    # ==========================

    raised = female_origin.astype(float)

    raised += (
        male_origin - female_origin
    ) * 0.22

    raised[1] = (
        female_origin[1] + 0.75
    )

    lift = dance_state["hand_lift"]

    target = (

        target * (1.0 - lift)

        + raised * lift

    )


    # ==========================
    # PHYSICAL ARM CONSTRAINTS
    # ==========================

    fs, fr = get_shoulder_world(
        state,
        dance_state,
        "female",
        1
    )

    ms, mr = get_shoulder_world(
        state,
        dance_state,
        "male",
        -1
    )

    for _ in range(24):

        for shoulder, reach in [
            (fs, fr),
            (ms, mr)
        ]:

            direction = target - shoulder

            distance = np.linalg.norm(
                direction
            )

            if distance > reach * 0.99:

                target = shoulder + (

                    direction / distance

                ) * reach * 0.99

    return target.astype("f4")


# ==============================
# MAIN LOOP
# ==============================

clock = pygame.time.Clock()

running = True
world_formed = False

smooth_features = {
    "energy": 0.0,
    "bass": 0.0,
    "mid": 0.0,
    "treble": 0.0
}

video_exporter = None

if args.export:
    video_exporter = VideoExporter(ctx, WIDTH, HEIGHT, fps=30)
    print("Starting silent HD video export...")
else:
    pygame.mixer.music.set_volume(1.0)
    pygame.mixer.music.play()
screenshot_requested = False

screenshots_dir = Path("screenshots")

screenshots_dir.mkdir(
    exist_ok=True
)
try:
    while running:

        if video_exporter is not None:
            dt = 1.0 / video_exporter.fps
        else:
            dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_F12:
                    screenshot_requested = True

                if event.key == pygame.K_ESCAPE:
                    running = False

        if not running:
            break

        if video_exporter is not None:
            music_time = video_exporter.time
        else:
            music_time = pygame.mixer.music.get_pos() / 1000.0

        if music_time < 0 or music_time >= timeline.duration:
            break

        time = timeline.get_story_time(music_time)


        # ==========================
        # AUDIO FEATURES
        # ==========================

        features = audio_engine.get_features(music_time)

        smoothing = 1.0 - np.exp(-8.0 * dt)

        for key in smooth_features:

            smooth_features[key] += (
                features[key] - smooth_features[key]
            ) * smoothing


        # ==========================
        # STORY STATE
        # ==========================

        state = animation.get_state(time)
        camera_state = camera.get_state(time)
        female_pose = gestures.get_pose(time)

        fade = state["fade"]

        dancing = time >= dance.start
        dance_state = None


        # ==========================
        # DANCE CHOREOGRAPHY
        # ==========================

        if dancing:

            dance_state = dance.get_state(
                time,
                smooth_features["energy"],
                beat_phase=beat_sync.get_phase(
                    music_time,
                    timeline.climax_time
                )
            )
            # Gentle cinematic camera tracking

            camera_follow = (
                0.45
                * animation.progress(time, 45.0, 48.0)
                * (
                    1.0 - animation.progress(
                        time, 62.0, 66.0
                    )
                )
            )

            target_angle = (
                -dance_state["orbit"] + 0.08
            )

            camera_state["angle"] = (
                camera_state["angle"]
                * (1.0 - camera_follow)
                + target_angle * camera_follow
            )
            for key in [
                "female_x", "female_z",
                "male_x", "male_z",
                "female_angle", "male_angle",
                "female_bob", "male_bob"
            ]:

                state[key] = dance_state[key]

            lift = dance_state["hand_lift"]

            center_x = (
                state["female_x"] + state["male_x"]
            ) / 2.0

            center_z = (
                state["female_z"] + state["male_z"]
            ) / 2.0

            factor = 1.0 - 0.28 * lift

            for name in ["female", "male"]:

                state[name + "_x"] = center_x + (
                    state[name + "_x"] - center_x
                ) * factor

                state[name + "_z"] = center_z + (
                    state[name + "_z"] - center_z
                ) * factor
            # ==========================
            # CINEMATIC FINALE CAMERA
            # ==========================

            finale_frame = animation.progress(
                time, 60.0, 65.0
            )

            finale_angle = (
                -dance_state["orbit"] - 0.20
            )

            camera_state["angle"] = (

                camera_state["angle"]
                * (1.0 - finale_frame)

                + finale_angle
                * finale_frame

            )


        # ==========================
        # HAND CONNECTION
        # ==========================

        female_origin = get_character_origin(
            state, "female"
        )

        male_origin = get_character_origin(
            state, "male"
        )

        female_hand_target = None
        male_hand_target = None

        female_left_target = None
        male_right_target = None

        if time >= connection.reach_start:

            if dancing:

                target = get_shared_dance_target(
                    state, dance_state, time
                )

            else:

                target = connection.get_target(
                    female_origin, male_origin, time
                )

            female_hand_target = world_to_local(
                target, state, "female"
            )

            male_hand_target = world_to_local(
                target, state, "male"
            )


            # ==========================
        # DANCE POSTURE & ROMANTIC DIP
        # ==========================

        if dancing:

            female_pitch = dance_state.get(
                "female_pitch", 0.0
            )

            male_pitch = dance_state.get(
                "male_pitch", 0.0
            )

            # Female hand on his shoulder

            shoulder = character_generator.pose_upper_body(
                np.array([[0.075, 0.58, 0.035]]),
                dance_state["male_sway"],
                male_pitch
            )[0]

            female_left_target = world_to_local(
                local_to_world(
                    shoulder, state, "male"
                ),
                state,
                "female"
            )

            # Romantic dip progress

            dip = np.clip(
                abs(female_pitch) / 20.0,
                0.0,
                1.0
            )

            # His hand moves from her waist to her back

            waist = np.array([
                -0.045,
                0.42,
                0.0
            ])

            back = np.array([
                -0.035,
                0.49,
                -0.035
            ])

            support = (
                waist * (1.0 - dip)
                + back * dip
            )

            support = character_generator.pose_upper_body(
                support.reshape(1, 3),
                dance_state["female_sway"],
                female_pitch
            )[0]

            male_right_target = world_to_local(
                local_to_world(
                    support, state, "female"
                ),
                state,
                "male"
            )

        # ==========================
        # REBIRTH LIGHTING
        # ==========================

        arrival_light = animation.progress(
            time, 40.0, 45.0
        )

        rebirth = animation.progress(
            time, 45.0, 52.0
        )

        ground_light = (
            0.35 * arrival_light + 0.65 * rebirth
        )

        flower_glow = animation.progress(
            time, 45.0, 56.0
        )

        tree_light = (
            0.20 * arrival_light
            + 0.80 * flower_glow
        )


        # ==========================
        # WORLD FORMATION
        # ==========================

        if time < 8.0:

            for name, buffer, color, start, end in [

                ("terrain", terrain_vbo, TERRAIN_COLOR, 2, 5),

                ("base", base_vbo, BASE_COLOR, 2, 5),

                ("tree", tree_vbo, TREE_COLOR, 5, 8)

            ]:

                points = formation.get_points(
                    name, time, start, end
                )

                buffer.write(
                    Materials.apply(points, color).tobytes()
                )

        elif not world_formed:

            terrain_vbo.write(terrain.tobytes())
            base_vbo.write(base.tobytes())
            tree_vbo.write(tree_points.tobytes())

            world_formed = True

        world_opacity = formation.get_opacity(time, 0, 2)
        tree_opacity = formation.get_opacity(time, 4, 1.5)

        world_ascii = formation.get_ascii_amount(time, 2, 6)
        tree_ascii = formation.get_ascii_amount(time, 5, 8)


        # ==========================
        # FEMALE ANIMATION
        # ==========================

        if dancing:

            female_local, female_hands = (
                character_generator.dance_female(
                    dance_state,
                    time,
                    right_target=female_hand_target,
                    left_target=female_left_target
                )
            )

            local_hand = female_hands["right_hand"]

        else:

            female_local = character_generator.animate_female(
                female_pose,
                time,
                hand_target=female_hand_target
            )

            if time < 15:

                formed = formation.get_points(
                    "female", time, 10, 15
                )

                progress = formation.progress(
                    time, 10, 15
                )

                female_local = formed + (
                    female_local - female_original
                ) * progress

            local_hand = character_generator.get_hand_position(
                female_pose,
                time,
                hand_target=female_hand_target
            )

        female_appearance = formation.get_opacity(time, 8, 2)
        female_ascii = formation.get_ascii_amount(time, 10, 15)

        female = transform_character(
            female_local, state, "female"
        )

        female_vbo.write(
            Materials.apply(
                female, CHARACTER_COLOR
            ).tobytes()
        )


        # ==========================
        # MALE ANIMATION
        # ==========================

        male_opacity = 0.0
        male_ascii = 0.0
        male_formation_glow = 0.0

        local_male_hand = None

        if time >= 40:

            if time < 43:

                male_local = materialization.get_points(
                    "male", time, 40, 43
                )

                male_opacity = materialization.get_opacity(time)
                male_ascii = materialization.get_ascii_amount(time)
                male_color = materialization.get_color(time)

                male_formation_glow = (
                    1.0 - animation.progress(time, 41, 43)
                )

            elif dancing:

                male_local, male_hands = (
                    character_generator.dance_male(
                        dance_state,
                        time,
                        left_target=male_hand_target,
                        right_target=male_right_target
                    )
                )

                local_male_hand = male_hands["left_hand"]

                male_opacity = 1.0
                male_color = CHARACTER_COLOR

            else:

                male_local = character_generator.animate_male(
                    time,
                    hand_target=male_hand_target
                )

                local_male_hand = (
                    character_generator.get_male_hand_position(
                        time,
                        hand_target=male_hand_target
                    )
                )

                male_opacity = 1.0
                male_color = CHARACTER_COLOR

            male = transform_character(
                male_local, state, "male"
            )

            male_vbo.write(
                Materials.apply(male, male_color).tobytes()
            )


        # ==========================
        # EMOTIONAL EFFECTS
        # ==========================

        hand_position = local_to_world(
            local_hand, state, "female"
        )

        heart_position = local_to_world(
            [0, 0.52, 0.045], state, "female"
        )

        connection_center = None

        if local_male_hand is not None:

            male_hand = local_to_world(
                local_male_hand, state, "male"
            )

            connection_center = (
                hand_position + male_hand
            ) / 2.0

        emotional_particles = effects.get_particles(
            time,
            hand_position,
            heart_position,
            flower_center,
            female_origin,
            male_origin,
            smooth_features["energy"]
        )

        if connection_center is not None:

            if 45 <= time <= 48:

                heartbeat = np.exp(
                    -((time - 45.5) / 0.45) ** 2
                )

                emotional_particles = effects.light_orb(
                    connection_center,
                    0.018 + heartbeat * 0.025,
                    time,
                    effects.GOLD,
                    0.20 + heartbeat * 0.35
                )[::12]

            elif 48 < time < 62:

                pulse = 0.5 + 0.5 * np.sin(time * 3)

                emotional_particles = effects.light_orb(
                    connection_center,
                    0.015 + smooth_features["energy"] * 0.008,
                    time,
                    effects.GOLD,
                    0.12 + pulse * 0.08
                    + smooth_features["energy"] * 0.08
                )[::12]

        if len(emotional_particles) > 0:

            effects_vbo.write(
                emotional_particles.tobytes()
            )


        # ==========================
        # FLOATING MEMORIES
        # ==========================

        memory_particles = memories_engine.get_particles(
            time, heart_position, hand_position
        )

        if len(memory_particles) > 0:
            memories_vbo.write(memory_particles.tobytes())


        # ==========================
        # FLOATING PETALS
        # ==========================

        couple_center = (
            female_origin + male_origin
        ) / 2.0

        petal_particles = petals_engine.get_particles(
            time,
            energy=smooth_features["energy"],
            bass=smooth_features["bass"],
            center=couple_center
        )

        if len(petal_particles) > 0:

            petals_vbo.write(
                petal_particles.tobytes()
            )


        # ==========================
        # CINEMATIC BLOOM: BEGIN
        # ==========================

        bloom_engine.begin()

        # Restore the ASCII texture after bloom processing

        ascii_renderer.bind(location=0)


        # ==========================
        # BACKGROUND
        # ==========================

        background = world_opacity * fade

        ctx.clear(
            (0.008 + rebirth * 0.008) * background,
            (0.008 + rebirth * 0.003) * background,
            0.012 * background
        )


        sky_engine.render(
            time,
            energy=smooth_features["energy"],
            warmth=state["warmth"],
            opacity=fade
        )


        # ==========================
        # SHADER UNIFORMS
        # ==========================

        uniforms = {
            "time": time,
            "warmth": state["warmth"],
            "rebirth": rebirth,
            "ground_light": ground_light,
            "flower_glow": flower_glow,
            "tree_light": tree_light,
            "camera_angle": camera_state["angle"],
            "camera_zoom": camera_state["zoom"]
        }

        uniforms.update(smooth_features)

        for key, value in uniforms.items():

            program[key].value = float(value)

        program["camera_target"].value = (
            camera_state["target_x"],
            camera_state["target_y"],
            camera_state["target_z"]
        )


        # ==========================
        # RENDER WORLD
        # ==========================

        render_particles(
            terrain_vao,
            opacity=world_opacity * fade,
            ascii_amount=world_ascii,
            ground=True
        )

        render_particles(
            base_vao,
            opacity=world_opacity * fade * 0.5,
            ascii_amount=world_ascii,
            ground=True
        )

        render_particles(
            tree_vao,
            opacity=tree_opacity * fade,
            ascii_amount=tree_ascii,
            tree=True
        )


        # ==========================
        # RENDER FLOWERS
        # ==========================

        render_particles(
            first_flower_vao,
            opacity=state["first_flower"] * fade,
            flower=True
        )

        render_particles(
            tree_flower_vao,
            opacity=fade,
            flower=True,
            vertices=int(
                len(tree_flowers) * state["tree_bloom"]
            )
        )

        garden_progress = (
            0.65 * animation.progress(time, 45, 51)
            + 0.35 * animation.progress(time, 51, 62)
        )

        render_particles(
            ground_flower_vao,
            opacity=fade,
            flower=True,
            vertices=int(
                len(ground_flowers) * garden_progress
            )
        )


        # ==========================
        # RENDER CHARACTERS
        # ==========================

        render_particles(
            female_vao,
            opacity=(
                female_appearance
                * state["female_opacity"]
                * fade
            ),
            ascii_amount=female_ascii,
            character=True
        )

        render_particles(
            male_vao,
            opacity=male_opacity * fade,
            ascii_amount=male_ascii,
            character=True,
            materializing=male_formation_glow
        )


        # ==========================
        # RENDER LIGHT EFFECTS
        # ==========================

        render_particles(
            effects_vao,
            opacity=fade,
            effect=True,
            vertices=len(emotional_particles)
        )


        # ==========================
        # RENDER FLOATING MEMORIES
        # ==========================

        render_particles(
            memories_vao,
            opacity=fade,
            petal=True,
            vertices=len(memory_particles)
        )


        # ==========================
        # RENDER FLOATING PETALS
        # ==========================

        render_particles(
            petals_vao,
            petal=True,
            vertices=len(petal_particles)
        )


        # ==========================
        # CINEMATIC BLOOM
        # ==========================

        bloom_strength = 0.18 + 0.14 * np.clip(
            (time - 45.0) / 7.0,
            0.0,
            1.0
        )

        finale_glow = (

            animation.progress(time, 61.0, 64.0)

            * (

                1.0 - animation.progress(
                    time, 65.0, 68.0
                )

            )

        )

        bloom_strength += 0.04 * finale_glow
        bloom_engine.render(
            strength=float(bloom_strength),
            warmth=state["warmth"]
        )
        title_engine.render(time)


        # ==========================
        # FINAL FADE
        # ==========================

        pygame.mixer.music.set_volume(fade)

        # ==========================
        # PORTFOLIO SCREENSHOT
        # ==========================

        if screenshot_requested:

            pixels = ctx.screen.read(
                components=3,
                alignment=1
            )

            screenshot = pygame.image.frombytes(
                pixels,
                (WIDTH, HEIGHT),
                "RGB",
                True
            )

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            filename = screenshots_dir / (
                f"reborn_{timestamp}.png"
            )

            pygame.image.save(
                screenshot,
                str(filename)
            )

            print(f"Screenshot saved: {filename}")

            screenshot_requested = False

        if video_exporter is not None:
            video_exporter.capture()

        pygame.display.flip()
finally:
    if video_exporter is not None:
        video_exporter.close()


# ==============================
# CLEANUP
# ==============================

pygame.mixer.music.stop()

for vao in [
    terrain_vao,
    base_vao,
    tree_vao,
    tree_flower_vao,
    ground_flower_vao,
    first_flower_vao,
    female_vao,
    male_vao,
    effects_vao,
    petals_vao,
    memories_vao
]:

    vao.release()

for buffer in [
    terrain_vbo,
    base_vbo,
    tree_vbo,
    tree_flower_vbo,
    ground_flower_vbo,
    first_flower_vbo,
    female_vbo,
    male_vbo,
    effects_vbo,
    petals_vbo,
    memories_vbo
]:

    buffer.release()

sky_engine.release()
bloom_engine.release()
ascii_renderer.release()
program.release()
title_engine.release()
pygame.quit()
