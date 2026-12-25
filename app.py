import gradio as gr

from tools import LANGUAGES, answer, summarise, translate


def build() -> gr.Blocks:
    with gr.Blocks(title="NLP Toolkit") as app:
        gr.Markdown("# NLP Toolkit\nSummarise, translate and ask, on models you run yourself.")

        with gr.Tab("Summarise"):
            text = gr.Textbox(label="Text", lines=10)
            button = gr.Button("Summarise", variant="primary")
            button.click(summarise, text, gr.Textbox(label="Summary", lines=4))

        with gr.Tab("Translate"):
            english = gr.Textbox(label="English text", lines=10)
            language = gr.Dropdown(list(LANGUAGES), value="Hindi", label="Translate into")
            button = gr.Button("Translate", variant="primary")
            button.click(translate, [english, language], gr.Textbox(label="Translation", lines=4))

        with gr.Tab("Ask a document"):
            file = gr.File(label="Text file", file_types=[".txt"], type="filepath")
            question = gr.Textbox(label="Question")
            button = gr.Button("Ask", variant="primary")
            button.click(answer, [file, question], gr.Textbox(label="Answer"))
    return app


if __name__ == "__main__":
    build().launch()
