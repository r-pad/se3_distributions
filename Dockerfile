# Replication image for r-pad/se3_distributions (IROS 2020): evaluation of the released
# orientation-distribution networks on DenseFusion features. No training.
#
#   docker build -t se3-distributions:demo .
#   python3 docker/fetch_data.py <data>            # about 3 GB of public downloads, on the host
#   DATA=<data> bash docker/run_demo.sh            # needs an NVIDIA GPU (about 2 GB of its memory)

# full (not slim) image: it brings gcc and git, so nothing has to be installed with apt
FROM python:3.7-bullseye

RUN pip install --no-cache-dir "setuptools<60" wheel "cython<3" numpy==1.19.5 scipy==1.5.4 \
        scikit-learn==0.24.2 "pillow<9" "matplotlib<3.4" "opencv-python-headless==4.5.5.64" \
        tqdm
# the CUDA 11.0 build: the default one of PyPI (CUDA 10.2) has no code for the RTX 30 series
RUN pip install --no-cache-dir torch==1.7.1+cu110 torchvision==0.8.2+cu110 \
        -f https://download.pytorch.org/whl/torch_stable.html

# The authors' forks, at the commits current on 2026-12-26
RUN set -e; mkdir /deps; cd /deps; \
    get() { git init -q "$1"; git -C "$1" fetch -q --depth 1 "https://github.com/r-pad/$1" "$2"; git -C "$1" checkout -q FETCH_HEAD; }; \
    get quat_math 0381cf03913c35fb38f5f2ac91712b9aa77ebc01; \
    get object_pose_utils e97456d2c903cc5492c257c3c4d80e6ab2f3c156; \
    get DenseFusion a22a1b5678a6e9099176bb657779a47c917266ff; \
    get bingham 0265fe03f20d06b1fd5e0a28bc3a98e46cf9b314; \
    pip install --no-cache-dir --no-deps ./quat_math ./object_pose_utils ./DenseFusion; \
    make -C bingham/c libbingham.a; \
    cd bingham/python; \
    CFLAGS="-I../c/include -I$(python -c 'import numpy; print(numpy.get_include())')" LDFLAGS="-L../c" python setup.py build_ext install; \
    cd /; rm -rf /deps

COPY setup.py README.md LICENSE /repo/
COPY src /repo/src
RUN cd /repo && pip install --no-cache-dir --no-deps .
COPY docker/prepare.py docker/evaluate.py /demo/

RUN useradd -m -u 1001 demo
USER demo
WORKDIR /demo
CMD ["python", "/demo/evaluate.py", "--help"]
