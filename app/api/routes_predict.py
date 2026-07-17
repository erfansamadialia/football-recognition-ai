from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.api.schemas import PredictResponse
from app.core.i18n import t
from app.inference.preprocessing import load_image_tensor

router = APIRouter()

@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    lang: str = Query("en", description="'en' or 'fa' for the response message."),
):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail=t("service_unavailable", lang))

    image_bytes = await file.read()
    try:
        tensor = load_image_tensor(image_bytes, predictor.image_size, **predictor.face_crop_settings)
    except ValueError:
        raise HTTPException(status_code=400, detail=t("invalid_image", lang))

    result = predictor.predict(tensor)
    message_key = "player_recognized" if result["player"] else "player_unknown"

    return PredictResponse(
        player=result["player"],
        confidence=result["confidence"],
        source=result["source"],
        message=t(message_key, lang),
    )
