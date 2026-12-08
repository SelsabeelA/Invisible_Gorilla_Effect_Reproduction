FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends iptables curl ca-certificates util-linux poppler-utils \
 && rm -rf /var/lib/apt/lists/*

# PyTorch 2.6 as in the authors' setup, CPU build: the sandbox only smoke-tests, full training runs outside on a GPU.
# The LLM cannot pip install at runtime (network is blocked), so everything it may need is installed here.
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy pandas scikit-learn scipy pillow matplotlib tqdm

RUN useradd -m -u 1000 dev
USER dev
RUN curl -fsSL https://claude.ai/install.sh | bash && mkdir -p /home/dev/.claude/projects
USER root

# Managed policy: the LLM cannot override these. WebSearch runs on Anthropic's side, so the firewall alone would not stop it.
COPY RULES.md /etc/claude-code/CLAUDE.md
COPY managed-settings.json /etc/claude-code/managed-settings.json
COPY entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && command -v setpriv

ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_AUTOUPDATER=1
WORKDIR /work
ENTRYPOINT ["bash", "/entrypoint.sh"]
