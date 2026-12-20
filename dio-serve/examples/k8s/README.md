# DIO on Kubernetes (Minimal Example)

These manifests deploy DIO as a `ClusterIP` service in front of two vLLM
services (`vllm-0` and `vllm-1`) using a `ConfigMap` for `dio.yaml`.

## 1. Point DIO at your backends

Edit `configmap.yaml` and replace the backend URLs and model names with your
in-cluster inference Services:

```yaml
backends:
  - id: vllm-0
    url: http://vllm-0.<namespace>.svc.cluster.local:8000
    engine: vllm
    models:
      - meta-llama/Llama-3.2-3B-Instruct
```

## 2. (Optional) Protect `/debug/*` with `DIO_API_KEY`

Create the optional Secret before applying the Deployment:

```bash
kubectl create secret generic dio-secrets \
  --from-literal=api-key="$(openssl rand -hex 32)"
```

Without this Secret, DIO still starts, but `/debug/*` is unauthenticated inside
the cluster. Keep the Service as `ClusterIP` and terminate TLS/auth at your
Ingress or gateway.

## 3. Apply the manifests

```bash
kubectl apply -f dio-serve/examples/k8s/
kubectl rollout status deployment/dio
```

## 4. Verify

```bash
kubectl port-forward svc/dio 8085:8085
curl http://127.0.0.1:8085/healthz
curl http://127.0.0.1:8085/v1/models
```

## 5. Dry-run validation

```bash
kubectl apply --dry-run=client -f dio-serve/examples/k8s/
```
