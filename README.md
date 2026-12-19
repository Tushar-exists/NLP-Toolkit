<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg">
    <img src="assets/readme/hero-light.svg" alt="NLP Toolkit: summarise, translate and ask, on models you run yourself" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-16181d?style=flat-square" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-16181d?style=flat-square" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-16181d?style=flat-square" alt="Transformers">
  <img src="https://img.shields.io/badge/Gradio-16181d?style=flat-square" alt="Gradio">
</p>

<p align="center">Three language tools in one page. The models run on your machine, so your text stays there.</p>

| Tool | What it does | Model |
|---|---|---|
| **Summarise** | Shortens long text | `t5-base` |
| **Translate** | English to 24 languages of India | `nllb-200-distilled-600M` |
| **Ask a document** | Answers questions about a `.txt` file | `distilbert-base-uncased-distilled-squad` |

<details>
<summary><b>Run it locally</b></summary>

<br>

Use Python 3.9 to 3.12. The first run downloads the models, so it takes a while.

```bash
git clone https://github.com/Tushar-exists/NLP-Toolkit.git
cd NLP-Toolkit
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install torch gradio transformers sentencepiece
python PT.py     # http://127.0.0.1:7860
```

</details>

---

<p align="center"><sub>Built by <a href="https://github.com/Tushar-exists">Tushar Kumar Bhushan</a> · MIT licence</sub></p>
