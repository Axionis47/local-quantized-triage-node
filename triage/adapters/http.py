from dataclasses import asdict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from triage.application import ScreenRequest


class ScreeningInput(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


def create_app(screen: ScreenRequest) -> FastAPI:
    app = FastAPI(title="Local Triage Node")

    @app.exception_handler(RequestValidationError)
    async def invalid_input(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            {"route": "hold", "reason": "invalid_input"},
            status_code=422,
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/triage")
    def triage(body: ScreeningInput) -> JSONResponse:
        return JSONResponse(
            asdict(screen.run(body.text)), headers={"Cache-Control": "no-store"}
        )

    return app
