# Deployment Guide - Translation Quality Dashboard

## Prerequisites

- Docker installed locally (for building)
- Access to DeepL's Harbor registry (harbor.deepl.dev)
- Access to DeepL's Kubernetes cluster
- GitLab CI/CD runner with k8s tags

## Files Overview

### Dockerfile
Multi-stage build configuration:
- **Build stage**: Installs dependencies and prepares application
- **Production stage**: Copies artifacts and runs with non-root user (UID 1000)
- Exposes port 8080
- Alpine Linux base for minimal image size

### .gitlab-ci.yml
GitLab CI/CD pipeline configuration:
- Uses DeepL's buildkit template from `gitlab-ci-lib`
- Builds and pushes Docker image to Harbor registry
- Image name: `harbor.deepl.dev/playground/translation-quality-dashboard`
- Tags images with commit SHA

### deployment.yaml
Kubernetes deployment configuration including:
- **Deployment**: 1 replica with security context
- **Service**: ClusterIP service exposing port 80 → 8080
- **Ingress**: HAProxy ingress for external access

## Environment Variables

The application requires these API keys as environment variables:

```bash
DEEPL_API_KEY=your_deepl_key
GOOGLE_API_KEY=your_google_key
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
PORT=8080  # Set by deployment.yaml
```

## Local Docker Build & Run

Build the Docker image:
```bash
docker build -t translation-quality-dashboard .
```

Run locally with environment variables:
```bash
docker run -p 8080:8080 \
  -e DEEPL_API_KEY=your_key \
  -e GOOGLE_API_KEY=your_key \
  -e OPENAI_API_KEY=your_key \
  -e ANTHROPIC_API_KEY=your_key \
  translation-quality-dashboard
```

Access at: http://localhost:8080

## GitLab CI/CD Deployment

### Step 1: Push to GitLab
```bash
git add Dockerfile .gitlab-ci.yml deployment.yaml
git commit -m "Add Docker and Kubernetes deployment configuration"
git push origin main
```

### Step 2: GitLab Pipeline
The pipeline will automatically:
1. Build Docker image using buildkit
2. Tag with commit SHA
3. Push to `harbor.deepl.dev/playground/translation-quality-dashboard`

### Step 3: Create Kubernetes Secret (One-time)
Before deploying to Kubernetes, create a secret with your API keys:

```bash
kubectl create secret generic translation-quality-secrets \
  --from-literal=deepl-api-key='your_deepl_key' \
  --from-literal=google-api-key='your_google_key' \
  --from-literal=openai-api-key='your_openai_key' \
  --from-literal=anthropic-api-key='your_anthropic_key' \
  -n your-namespace
```

### Step 4: Update deployment.yaml
Uncomment the secret environment variables in `deployment.yaml`:

```yaml
env:
- name: PORT
  value: "8080"
- name: DEEPL_API_KEY
  valueFrom:
    secretKeyRef:
      name: translation-quality-secrets
      key: deepl-api-key
- name: GOOGLE_API_KEY
  valueFrom:
    secretKeyRef:
      name: translation-quality-secrets
      key: google-api-key
- name: OPENAI_API_KEY
  valueFrom:
    secretKeyRef:
      name: translation-quality-secrets
      key: openai-api-key
- name: ANTHROPIC_API_KEY
  valueFrom:
    secretKeyRef:
      name: translation-quality-secrets
      key: anthropic-api-key
```

### Step 5: Deploy to Kubernetes
```bash
kubectl apply -f deployment.yaml -n your-namespace
```

### Step 6: Verify Deployment
Check pod status:
```bash
kubectl get pods -n your-namespace | grep translation-quality
```

Check service:
```bash
kubectl get svc translation-quality-dashboard -n your-namespace
```

Check ingress:
```bash
kubectl get ingress translation-quality-dashboard -n your-namespace
```

View logs:
```bash
kubectl logs -f deployment/translation-quality-dashboard -n your-namespace
```

## Access the Application

Once deployed, access at:
```
https://translation-quality-dashboard.k.fal-dev.deepl.dev
```

## Updating the Deployment

### Update Image
After pushing new code to GitLab, update the deployment to use the new image:

```bash
# Get the commit SHA from GitLab
kubectl set image deployment/translation-quality-dashboard \
  translation-quality-dashboard=harbor.deepl.dev/playground/translation-quality-dashboard:COMMIT_SHA \
  -n your-namespace
```

Or edit deployment.yaml to change `:latest` to `:COMMIT_SHA` and reapply:
```bash
kubectl apply -f deployment.yaml -n your-namespace
```

### Rolling Restart
Restart pods without changing the image:
```bash
kubectl rollout restart deployment/translation-quality-dashboard -n your-namespace
```

## Troubleshooting

### Pod not starting
Check events:
```bash
kubectl describe pod <pod-name> -n your-namespace
```

### Application errors
Check logs:
```bash
kubectl logs <pod-name> -n your-namespace
```

### Secret not found
Verify secret exists:
```bash
kubectl get secret translation-quality-secrets -n your-namespace
```

### Image pull errors
Verify Harbor credentials:
```bash
kubectl get secret -n your-namespace | grep harbor
```

## Security Considerations

1. **Non-root execution**: Container runs as UID 1000
2. **Dropped capabilities**: All Linux capabilities dropped
3. **No privilege escalation**: `allowPrivilegeEscalation: false`
4. **Seccomp profile**: Runtime default security profile
5. **API keys in secrets**: Never commit API keys to git
6. **Network policies**: Uses `allow-from: public` and `allow-to/fal-ingress` labels

## Monitoring

### Resource Usage
```bash
kubectl top pod <pod-name> -n your-namespace
```

### Health Check
```bash
curl https://translation-quality-dashboard.k.fal-dev.deepl.dev
```

## Scaling

To increase replicas:
```bash
kubectl scale deployment translation-quality-dashboard --replicas=3 -n your-namespace
```

Or edit `deployment.yaml`:
```yaml
spec:
  replicas: 3
```

## Cleanup

Remove deployment:
```bash
kubectl delete -f deployment.yaml -n your-namespace
```

Remove secret:
```bash
kubectl delete secret translation-quality-secrets -n your-namespace
```
