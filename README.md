# FoodVision 101

[**Open GitHub Pages**](https://subham107-py.github.io/Foodvision_101/) · [**Open Streamlit**](https://foodvision101byrai.streamlit.app/)

FoodVision 101 identifies a dish from a photo. Choose one of four models to see its five most likely matches across 101 food categories, ranked by confidence.

## Choose a version

| Version | Where your photo is processed | What to expect |
| --- | --- | --- |
| [GitHub Pages](https://subham107-py.github.io/Foodvision_101/) | On your device using ONNX Runtime Web | Your photo stays in the browser. The first prediction downloads the selected model, which can be several hundred MB. |
| [Streamlit](https://foodvision101byrai.streamlit.app/) | On the Streamlit server using PyTorch | Your browser uploads the photo to the server. The server runs the model on CUDA when available or on CPU otherwise. |

## Try a prediction

1. Open either version and choose a model.
2. Drop a JPG, JPEG or PNG into the upload area, or select **Browse files**. Use a well-lit photo with one dish in the center.
3. Review the five predictions that appear automatically. Switch models to compare results for the same photo.

A confidence score shows how strongly the model favors a label. Even if the dish is outside Food-101, the model will still suggest five matches.

## Models

| Architecture | Training approach | Checkpoint in `models/` |
| --- | --- | --- |
| ConvNeXt Tiny | Full fine-tuning | `food101_model_convnexttiny_fullfinetune.pth` |
| ConvNeXt Tiny | Frozen backbone | `food101_model_convnexttiny_basefreeze.pth` |
| ConvNeXt Base | Frozen backbone | `food101_model_convnextbase_base_freeze.pth` |
| EfficientNet-B4 | Fine-tuning | `food101_model.pth` |

Both versions use the [model catalog](models/model_catalog.json) and the same [ordered class labels](data/food-101/meta/classes.txt). Each model has its own resize, crop and normalization settings. Browser and Python image resizing can produce slightly different scores.

<details>
<summary>View all 101 food categories</summary>

Apple pie, Baby back ribs, Baklava, Beef carpaccio, Beef tartare, Beet salad, Beignets, Bibimbap, Bread pudding, Breakfast burrito, Bruschetta, Caesar salad, Cannoli, Caprese salad, Carrot cake, Ceviche, Cheesecake, Cheese plate, Chicken curry, Chicken quesadilla, Chicken wings, Chocolate cake, Chocolate mousse, Churros, Clam chowder, Club sandwich, Crab cakes, Creme brulee, Croque madame, Cup cakes, Deviled eggs, Donuts, Dumplings, Edamame, Eggs benedict, Escargots, Falafel, Filet mignon, Fish and chips, Foie gras, French fries, French onion soup, French toast, Fried calamari, Fried rice, Frozen yogurt, Garlic bread, Gnocchi, Greek salad, Grilled cheese sandwich, Grilled salmon, Guacamole, Gyoza, Hamburger, Hot and sour soup, Hot dog, Huevos rancheros, Hummus, Ice cream, Lasagna, Lobster bisque, Lobster roll sandwich, Macaroni and cheese, Macarons, Miso soup, Mussels, Nachos, Omelette, Onion rings, Oysters, Pad thai, Paella, Pancakes, Panna cotta, Peking duck, Pho, Pizza, Pork chop, Poutine, Prime rib, Pulled pork sandwich, Ramen, Ravioli, Red velvet cake, Risotto, Samosa, Sashimi, Scallops, Seaweed salad, Shrimp and grits, Spaghetti bolognese, Spaghetti carbonara, Spring rolls, Steak, Strawberry shortcake, Sushi, Tacos, Takoyaki, Tiramisu, Tuna tartare, Waffles.

</details>

## Run Streamlit locally

Use Python 3.11, Git and Git LFS. The trained checkpoints and class labels are enough for prediction. You can skip downloading the full Food-101 image dataset.

```bash
git lfs install
git clone https://github.com/subham107-py/Foodvision_101.git
cd Foodvision_101
git lfs pull
```

If you already cloned the repository, run `git lfs pull` from its root. Then follow the commands for your system.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the URL printed in your terminal, usually [localhost:8501](http://localhost:8501). These commands use the virtual environment directly, so PowerShell activation is optional.

## How GitHub Pages works

Edit [studio.html](studio.html) to change the browser interface. The repository’s [index.html](index.html) redirects to the template. Opening either source file locally skips the model build.

The [Pages workflow](.github/workflows/pages.yml) runs on relevant changes to `main` or when started manually in GitHub Actions. It converts the available PyTorch checkpoints to ONNX, compares each export against PyTorch on a test input, and inserts the model catalog into the HTML. It publishes that generated page as both `index.html` and `studio.html` alongside the ONNX files.

The browser runs predictions independently of Streamlit. Edit [app.py](app.py) for the Python interface. See [food101notebook.ipynb](food101notebook.ipynb) for training experiments.

## Add a model

Place the checkpoint in `models/` and add an entry to [model_catalog.json](models/model_catalog.json). For example, a new EfficientNet-B4 checkpoint could use this entry.

```json
{
  "id": "my-model",
  "name": "My Food Model",
  "description": "EfficientNet-B4 fine-tuned on Food-101.",
  "architecture": "EfficientNet-B4",
  "checkpoint": "models/my_food_model.pth",
  "classes": null
}
```

Use `null` for the standard Food-101 labels or provide a list in the model’s output order. Supported architecture names are `ConvNeXt Tiny`, `ConvNeXt Base` and `EfficientNet-B4`. Both versions also accept `Effnetb4`. To support a new architecture, register its model factory and transforms in both `app.py` and the Pages workflow.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| A model is missing | Run `git lfs pull` and check that the checkpoint path and architecture match the catalog. For Pages, check the latest [workflow run](https://github.com/subham107-py/Foodvision_101/actions/workflows/pages.yml). |
| Python reports a missing module | Install [requirements.txt](requirements.txt) with the same virtual environment used to run Streamlit. |
| The browser runs out of memory | Try EfficientNet-B4 or use the hosted Streamlit version to run inference on the server. |
| Class labels are missing | Restore `data/food-101/meta/classes.txt` from the repository. |

## Dataset and limitations

The models use the [Food-101 dataset](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/). Review the [dataset license agreement](data/food-101/license_agreement.txt) before redistributing images. FoodVision predicts dish names only. It cannot verify ingredients, allergens or nutritional content.
