FROM python:3.11-slim
RUN pip install --no-cache-dir torch==2.11.0 "newton[sim]==1.6.0" warp-lang==1.18.0 mujoco==3.12.0 mujoco-warp==3.12.0 \
    numpy==2.4.4 huggingface_hub==1.11.0 safetensors mcp==2.3.0
WORKDIR /code
ENV PYTHONPATH=/code
COPY eng_ai_agents eng_ai_agents
