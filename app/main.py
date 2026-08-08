from fastapi import FastAPI, Request, HTTPException

import app.modelcalcs.data_cleaning as dc
import app.modelcalcs.model_training as mt
import app.modelcalcs.results_eval as res

app = FastAPI()

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/train")
def train_models_endpoint(dataset: str):
    """
    Endpoint to trigger model training.

    Returns:
    dict: A dictionary of model results.
    """

    model_df = dc.prep_model_df(dataset)
    results = mt.train_models(model_df, output_dir=f"app/modelcalcs/results/{dataset}")
    shooter_leaderboard = res.shooter_skill(folder=dataset)
    return {"status": "success", "message": f"Model training triggered for dataset: {dataset}", "results": results, "shooter_leaderboard": shooter_leaderboard}
    