FROM pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime@sha256:a77983eb7a3042ccf41a94da547a7f54a47fb70da15c36d67a8e8a329ebaa098

WORKDIR /app

# Pin versions that match the serving runtime to avoid weight format surprises.
# The base image ships torch in the OS Python (PEP 668 externally-managed); installing next
# to it is fine because the container is single-purpose.
#
# datasets must be >=4.8.5: 3.6.0's (and 4.0.0's — the TORCHVISION_AVAILABLE guard there only
# checks that torchvision is imported, not that VideoReader exists in it) torch formatter
# imports torchvision.io.VideoReader unconditionally, which this image's torchvision (0.29) no
# longer exports (video decoding moved out of torchvision — huggingface/datasets#8085). #8087
# wraps the import in try/except ImportError; confirmed present starting at 4.8.5. Without
# this, dataset.set_format("torch") crashes before any training step runs.
RUN pip install --no-cache-dir --break-system-packages \
    transformers==4.57.3 \
    datasets==4.8.5 \
    accelerate==1.8.0 \
    minio==7.2.15

COPY train.py upload_checkpoint.sh download_checkpoint.sh delete_checkpoint.sh ./
RUN chmod +x upload_checkpoint.sh download_checkpoint.sh delete_checkpoint.sh

ENTRYPOINT ["python", "train.py"]
