# Reproduction image for arXiv:2603.05228 (Table 3 / Figure 2, Uniform Attention Ablation).
# Build from the reproduction directory:
#   docker build -f env/Dockerfile -t grokking-repro:2603.05228 .
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    MPLBACKEND=Agg \
    TQDM_DISABLE=1 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# Fully pinned environment (`pip freeze` of this image; see env/requirements-top.txt for the top-level pins).
COPY env/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt

# Authors' Table 3 notebook at the claim-card-pinned commit, verified by SHA-256 of the raw git blob.
# It is fetched at build time and not redistributed (the upstream repository has no LICENSE file).
ADD --checksum=sha256:c02ff7995e7532012a1b144041cad96c904ce582588406ad1c99f5cd0bcc6605 \
    https://raw.githubusercontent.com/AlperYildirim1/geometric-grokking/a73f13ec9c5b5af6b8abee796956b0a52927e76a/Final_No_attention_all_models.ipynb \
    /opt/upstream/Final_No_attention_all_models.ipynb

ENV UPSTREAM_NOTEBOOK=/opt/upstream/Final_No_attention_all_models.ipynb \
    UPSTREAM_COMMIT=a73f13ec9c5b5af6b8abee796956b0a52927e76a

WORKDIR /workspace
CMD ["python", "scripts/run_profile.py", "--profile", "test"]
