FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=4 \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 1. Install CPU-only PyTorch first (magnipy imports torch; avoids multi-GB CUDA wheel)
RUN pip install --upgrade pip==24.3.1 setuptools==75.6.0 wheel==0.45.1 && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1

# 2. Install pinned Table 1 + Table S.1 scientific, kernel, and TDA dependencies
COPY env/requirements-table1.txt /tmp/requirements-table1.txt
RUN pip install -r /tmp/requirements-table1.txt

# 3. Install magnipy at pinned commit (branch magnitude_computations) without re-resolving scipy/torch
RUN pip install --no-deps "git+https://github.com/aidos-lab/magnipy.git@006af508f706a1bb1fdbb74c67ce691ea0772f03"

# 4. Install karateclub==1.3.3 with --no-deps (all runtime deps pinned above; bypasses outdated networkx<2.7 / numpy<1.23 metadata)
RUN pip install --no-deps --no-build-isolation karateclub==1.3.3

# 5. Clone unmodified upstream repository at the exact claim-card pinned commit
RUN mkdir -p /opt/upstream && \
    git clone https://github.com/aidos-lab/diversity_curves.git /opt/upstream/diversity_curves && \
    git -C /opt/upstream/diversity_curves checkout 636b834ac5a70b923472600153cb5d863e83c512 && \
    pip install --no-deps -e /opt/upstream/diversity_curves

# 6. Apply documented 1-line fix to third-party toper==1.0.3 (missing max_len arg in reduce_thresholds)
COPY patches/toper-1.0.3-threshold-reduction.patch /tmp/toper-1.0.3-threshold-reduction.patch
RUN python -c "p='/usr/local/lib/python3.10/site-packages/toper/threshold_reduction.py'; s=open(p).read(); assert 'reduce_list(thresholds)' in s; open(p,'w').write(s.replace('reduce_list(thresholds)', 'reduce_list(thresholds, max_len)', 1))"

ENV UPSTREAM_DIR=/opt/upstream/diversity_curves
ENV PYTHONPATH=/workspace:/opt/upstream/diversity_curves

CMD ["python", "scripts/run_all.py", "--profile", "full", "--in-container"]
