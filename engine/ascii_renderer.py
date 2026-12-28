
import pygame
import moderngl


class ASCIIRenderer:

    def __init__(self, ctx):

        self.ctx = ctx

        self.characters = "@#%&01+*X:.-"

        self.columns = 6
        self.rows = 2

        self.cell_size = 32

        self.texture = self.create_atlas()


    # ==========================
    # CREATE ASCII TEXTURE ATLAS
    # ==========================

    def create_atlas(self):

        if not pygame.font.get_init():

            pygame.font.init()

        font = pygame.font.SysFont(
            "consolas",
            26,
            bold=True
        )

        width = (
            self.columns * self.cell_size
        )

        height = (
            self.rows * self.cell_size
        )

        surface = pygame.Surface(
            (width, height),
            pygame.SRCALPHA
        )

        surface.fill((0, 0, 0, 0))

        for index, character in enumerate(
            self.characters
        ):

            column = index % self.columns

            row = index // self.columns

            glyph = font.render(
                character,
                True,
                (255, 255, 255)
            )

            x = (
                column * self.cell_size
                + (self.cell_size
                   - glyph.get_width()) // 2
            )

            y = (
                row * self.cell_size
                + (self.cell_size
                   - glyph.get_height()) // 2
            )

            surface.blit(glyph, (x, y))


        # Convert Pygame surface to GPU texture

        texture_data = pygame.image.tostring(
            surface,
            "RGBA",
            False
        )

        texture = self.ctx.texture(
            (width, height),
            4,
            texture_data
        )

        texture.filter = (
            moderngl.LINEAR,
            moderngl.LINEAR
        )

        texture.repeat_x = False
        texture.repeat_y = False

        return texture


    # ==========================
    # BIND TEXTURE
    # ==========================

    def bind(self, location=0):

        self.texture.use(
            location=location
        )


    # ==========================
    # RELEASE GPU MEMORY
    # ==========================

    def release(self):

        self.texture.release()
