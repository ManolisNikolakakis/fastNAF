# Docker and k8s Instructions

## Docker
To build the docker container with the NAF and TIGRE conda environments, run the following command:
```bash
cd docker && bash build_container.sh
```
or pull the docker container named 

## Kubernetes
To deploy an interactive pod, modify `./kubernetes/pod.yaml` at the marked locations, then run
```bash
kubectl create -f kubernetes/pod.yaml
```

Once the pod is set up and you have configured your persistent volume with the config files and git repo you must:
1. Modify `kubernetes/train_sweep.yaml` at the marked locations
2. Run the following command to train
```bash
kubectl create -f kubernetes/train_sweep.yaml
```

## WandB credentials
Add WandB credentials to the cluster and expose them to your pod as env vars.

- Create a secret (replace placeholders):

```bash
kubectl create secret generic wandb-secret --from-literal=api_key=YOUR_WANDB_API_KEY --namespace YOUR_NAMESPACE
```

- Expose the key to your container by adding to the container's `env:` in `kubernetes/pod.yaml` (or in the Job `kubernetes/train.yaml`):

```yaml
- name: WANDB_API_KEY
  valueFrom:
    secretKeyRef:
      name: wandb-secret
      key: api_key
- name: WANDB_PROJECT
  value: your_project_name    # optional
- name: WANDB_ENTITY
  value: your_entity_name     # optional
```
