# AWS EC2 Deployment Guide for Pharma Tracker

This guide outlines the steps to deploy the Pharma Tracker Live Dashboard to an AWS EC2 instance using Docker.

## Prerequisites
- An AWS Account
- Basic knowledge of the AWS Management Console
- SSH client (e.g., Terminal, PuTTY)

## 1. Launching the EC2 Instance

1. Go to the EC2 Dashboard in the AWS Management Console.
2. Click **Launch Instances**.
3. **Name**: `Pharma-Tracker-Node`
4. **AMI**: Select **Ubuntu Server 22.04 LTS**.
5. **Instance Type**: Since YOLO inference requires some compute power, choose at least a `t3.medium` or `t3.large`. (For GPU acceleration, consider a `g4dn.xlarge` with the Deep Learning AMI).
6. **Key Pair**: Select an existing key pair or create a new one (save the `.pem` file securely).
7. **Network Settings**:
   - Create a new Security Group or select an existing one.
   - **Allow SSH traffic** from anywhere (or your specific IP).
   - **Allow Custom TCP traffic** on port `8000` from anywhere (0.0.0.0/0) to allow access to the dashboard.

## 2. Connect to the Instance

Open your terminal and SSH into the instance using the public IP:

```bash
ssh -i /path/to/your-key.pem ubuntu@<YOUR_EC2_PUBLIC_IP>
```

## 3. Install Docker

Run the following commands to install Docker on the Ubuntu instance:

```bash
# Update package index
sudo apt-get update

# Install dependencies
sudo apt-get install -y ca-certificates curl gnupg

# Add Docker's official GPG key
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg

# Set up the repository
echo \
  "deb [arch="$(dpkg --print-architecture)" signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  "$(. /etc/os-release && echo "$VERSION_CODENAME")" stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# Install Docker Engine
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

# Allow non-root user to run docker
sudo usermod -aG docker ubuntu
```

*Log out and log back in for the group changes to take effect.*

## 4. Deploy the Application

1. **Transfer Files**: Copy your project files to the EC2 instance. You can use Git to clone your repository.

```bash
git clone <your_repository_url>
cd dheera
```

2. **Build the Docker Image**:
Make sure you are in the root directory where the `Dockerfile` is located.

```bash
docker build -t pharma-tracker .
```

3. **Run the Docker Container**:
Run the container, mapping port 8000 on the host to port 8000 in the container. Make sure the volume is mounted if you want to use a specific test video.

```bash
docker run -d -p 8000:8000 --name tracker-live pharma-tracker
```

## 5. Access the Dashboard

Open a web browser and navigate to:

```
http://<YOUR_EC2_PUBLIC_IP>:8000
```

You should see the Pharma Tracker Live Dashboard. If you configured `test_video.avi` in `tracker_app/config/config.yaml`, the video should automatically begin streaming and processing.

## Future Upgrade Path to WebRTC

To upgrade this architecture to WebRTC later:
1. You will need to install [MediaMTX](https://github.com/bluenviron/mediamtx) on the EC2 instance.
2. Modify `tracker_app/app/streaming/streamer.py` to push frames via FFmpeg to `rtsp://localhost:8554/mystream`.
3. Update `dashboard/index.html` to connect to the WebRTC endpoint provided by MediaMTX (usually port `8889`).
