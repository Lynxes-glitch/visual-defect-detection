FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && python -m pip install --no-cache-dir -r requirements.txt onnx onnxruntime \
    && python -m pip check

# Bundle the extractor weights so the built image can run without network access.
RUN python -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=False, check_hash=True)' \
    && chmod -R a+rX "$TORCH_HOME"

COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/
COPY conftest.py ./

RUN useradd --create-home --uid 10001 app \
    && install -d -o app -g app models outputs

USER app
ENTRYPOINT ["python"]
CMD ["scripts/demo_synthetic.py"]
