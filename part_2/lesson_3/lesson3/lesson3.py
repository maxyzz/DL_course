import reflex as rx

from lesson3.text_suggestion import get_text_suggester


class Suggestions(rx.State):
    suggestions: list[list[str, str]] = []
    sug_index: int = -1

    text: str = ''

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text_suggester = get_text_suggester()

    def update_suggestions(self, input_text):
        if input_text == '':
            self.clear_all()
        else:
            text = self.text_suggester.suggest_text(input_text)
            text = [' '.join(t) for t in text]
            self.suggestions = [[t, 'white'] for t in text]
            self.sug_index = -1
            self.text = input_text

    def on_key_down(self, key):
        if key == "Enter" or key == "Tab":
            chosen = self.suggestions[self.sug_index][0]
            self.text = ' '.join(self.text.split()[:-1] + [chosen])
            self.update_suggestions(self.text)

        elif key == 'ArrowDown' or key == 'ArrowUp':
            if self.sug_index != -1:
                self.suggestions[self.sug_index][1] = 'white'

            if key == 'ArrowDown':
                self.sug_index += 1
            else:
                self.sug_index -= 1

            self.sug_index = self.sug_index % len(self.suggestions)
            self.suggestions[self.sug_index][1] = 'lightblue'

    def clear_all(self):
        self.suggestions = []
        self.sug_index = -1
        self.text = ''
        rx.set_value("input1", "")


def show_suggestion(value):
    return rx.box(rx.text(value[0]), bg=value[1])
    

def index():
    return rx.vstack(
            rx.hstack(
                rx.input(
                    placeholder="Type text here ...",
                    on_change=Suggestions.update_suggestions,
                    on_key_down=Suggestions.on_key_down,
                    value=Suggestions.text,
                    width="25em",
                    id="input1",
                ),
                rx.button("Erase", on_click=Suggestions.clear_all)
            ),
            rx.grid(
                rx.foreach(
                    Suggestions.suggestions,
                    show_suggestion,
                ),
                columns='1',
            ),
            align="center",
        )

app = rx.App()
app.add_page(index)
