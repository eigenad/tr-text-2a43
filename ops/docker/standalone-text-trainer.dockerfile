FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 DS_BUILD_OPS=0
COPY requirements/trainer.lock.txt /app/requirements/trainer.lock.txt
RUN python -m pip install --no-cache-dir --require-hashes --no-deps --no-build-isolation -r /app/requirements/trainer.lock.txt
COPY src /app/src
RUN python -c "import torch, accelerate, datasets, deepspeed, peft, pyarrow, pydantic, safetensors, transformers; import sn56_text.worker"
ENTRYPOINT ["python", "-m", "sn56_text"]

