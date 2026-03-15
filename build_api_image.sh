#!/usr/bin/env bash
set -euo pipefail

# Build Docker image for the Factors API only.
#
# Usage (backwards compatible):
#   ./build_api_image.sh                        # builds stock-analysis-factors-api:latest
#   ./build_api_image.sh my-image 1.0.0         # positional: image + tag
#
# With options:
#   ./build_api_image.sh \
#     --image-name stock-analysis-factors-api \
#     --tag 1.0.0 \
#     --platform linux/amd64 \
#     --registry my-registry.example.com/my-project \
#     --push
#
# Options:
#   --image-name, -n   Image name (default: stock-analysis-factors-api)
#   --tag, -t          Image tag (default: latest)
#   --platform, -p     Target platform, e.g. linux/amd64
#   --registry, -r     Registry/repository prefix, e.g. registry.gitlab.com/user/project
#   --push             Push image to registry after build

IMAGE_NAME="stock-analysis-factors-api"
IMAGE_TAG="latest"
PLATFORM=""
REGISTRY=""
PUSH=0

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-name|-n)
      IMAGE_NAME="$2"
      shift 2
      ;;
    --tag|-t)
      IMAGE_TAG="$2"
      shift 2
      ;;
    --platform|-p)
      PLATFORM="$2"
      shift 2
      ;;
    --registry|-r)
      REGISTRY="$2"
      shift 2
      ;;
    --push)
      PUSH=1
      shift
      ;;
    *)
      # Fallback to old positional args: IMAGE_NAME IMAGE_TAG
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ ${#POSITIONAL[@]} -ge 1 ]]; then
  IMAGE_NAME="${POSITIONAL[0]}"
fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then
  IMAGE_TAG="${POSITIONAL[1]}"
fi

REGISTRY_CLEAN="${REGISTRY%/}"
if [[ -n "$REGISTRY_CLEAN" ]]; then
  IMAGE_REF="${REGISTRY_CLEAN}/${IMAGE_NAME}:${IMAGE_TAG}"
else
  IMAGE_REF="${IMAGE_NAME}:${IMAGE_TAG}"
fi

BUILD_ARGS=()
if [[ -n "$PLATFORM" ]]; then
  BUILD_ARGS+=(--platform "$PLATFORM")
fi

echo "Building image: ${IMAGE_REF}"
if [[ -n "$PLATFORM" ]]; then
  echo "  Platform: ${PLATFORM}"
fi

docker build "${BUILD_ARGS[@]}" -f Dockerfile.api -t "${IMAGE_REF}" .

if [[ "$PUSH" -eq 1 ]]; then
  echo
  echo "Pushing image: ${IMAGE_REF}"
  docker push "${IMAGE_REF}"
fi

echo
echo "Built image: ${IMAGE_REF}"
echo
echo "Example run command:"
echo "  docker run --rm -p 8000:8000 \\"
echo "    -e STOCK_ANALYSIS_CONFIG=/app/config/config.yaml \\"
echo "    ${IMAGE_REF}"
echo

