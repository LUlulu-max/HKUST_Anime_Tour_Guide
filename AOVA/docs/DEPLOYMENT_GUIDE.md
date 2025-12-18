# AOVA 部署指南

## 部署架构

```
                          ┌─────────────┐
                          │   Nginx     │
                          │  (反向代理)  │
                          └──────┬──────┘
                                 │
                ┌────────────────┼────────────────┐
                │                │                │
         ┌──────▼──────┐  ┌─────▼─────┐  ┌──────▼──────┐
         │   Frontend  │  │  Backend  │  │   Celery    │
         │  (Next.js)  │  │  FastAPI  │  │   Worker    │
         └─────────────┘  └─────┬─────┘  └──────┬──────┘
                                 │                │
                        ┌────────┼────────────────┤
                        │        │                │
                 ┌──────▼──┐  ┌──▼───┐     ┌─────▼─────┐
                 │PostgreSQL│  │Redis │     │  MongoDB  │
                 └──────────┘  └──────┘     └───────────┘
```

## 方案1: Docker Compose部署（推荐用于开发/小规模）

### 1. 创建Docker Compose配置

创建 `docker-compose.yml`:

```yaml
version: '3.8'

services:
  # PostgreSQL数据库
  postgres:
    image: postgres:15
    container_name: aova_postgres
    environment:
      POSTGRES_USER: aova
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-password}
      POSTGRES_DB: aova_db
    volumes:
      - postgres_data:/var/lib/postgresql/data
    ports:
      - "5432:5432"
    networks:
      - aova_network
    restart: unless-stopped

  # Redis缓存
  redis:
    image: redis:7-alpine
    container_name: aova_redis
    ports:
      - "6379:6379"
    networks:
      - aova_network
    restart: unless-stopped

  # MongoDB（存储资产文件元数据）
  mongodb:
    image: mongo:6
    container_name: aova_mongodb
    environment:
      MONGO_INITDB_ROOT_USERNAME: aova
      MONGO_INITDB_ROOT_PASSWORD: ${MONGO_PASSWORD:-password}
    volumes:
      - mongodb_data:/data/db
    ports:
      - "27017:27017"
    networks:
      - aova_network
    restart: unless-stopped

  # MinIO对象存储（可选，用于文件存储）
  minio:
    image: minio/minio:latest
    container_name: aova_minio
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: ${MINIO_ROOT_USER:-minioadmin}
      MINIO_ROOT_PASSWORD: ${MINIO_ROOT_PASSWORD:-minioadmin}
    volumes:
      - minio_data:/data
    ports:
      - "9000:9000"
      - "9001:9001"
    networks:
      - aova_network
    restart: unless-stopped

  # 后端API服务
  backend:
    build:
      context: ./backend
      dockerfile: Dockerfile
    container_name: aova_backend
    environment:
      - DATABASE_URL=postgresql://aova:${POSTGRES_PASSWORD:-password}@postgres:5432/aova_db
      - REDIS_URL=redis://redis:6379/0
      - MONGODB_URL=mongodb://aova:${MONGO_PASSWORD:-password}@mongodb:27017
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - SECRET_KEY=${SECRET_KEY:-your-secret-key-change-me}
    volumes:
      - ./backend:/app
      - uploads_data:/app/uploads
      - models_data:/app/models
    ports:
      - "8000:8000"
    depends_on:
      - postgres
      - redis
      - mongodb
    networks:
      - aova_network
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

  # Celery Worker（视频生成任务）
  celery_worker:
    build:
      context: ./backend
      dockerfile: Dockerfile.celery
    container_name: aova_celery_worker
    command: celery -A tasks.celery_app worker --loglevel=info --concurrency=2
    environment:
      - DATABASE_URL=postgresql://aova:${POSTGRES_PASSWORD:-password}@postgres:5432/aova_db
      - REDIS_URL=redis://redis:6379/0
      - MONGODB_URL=mongodb://aova:${MONGO_PASSWORD:-password}@mongodb:27017
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    volumes:
      - ./backend:/app
      - uploads_data:/app/uploads
      - models_data:/app/models
    depends_on:
      - postgres
      - redis
      - mongodb
      - backend
    networks:
      - aova_network
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped

  # 前端服务
  frontend:
    build:
      context: ./frontend
      dockerfile: Dockerfile
    container_name: aova_frontend
    environment:
      - NEXT_PUBLIC_API_URL=http://backend:8000
    ports:
      - "3000:3000"
    depends_on:
      - backend
    networks:
      - aova_network
    restart: unless-stopped

  # Nginx反向代理
  nginx:
    image: nginx:alpine
    container_name: aova_nginx
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./nginx/ssl:/etc/nginx/ssl:ro
    ports:
      - "80:80"
      - "443:443"
    depends_on:
      - frontend
      - backend
    networks:
      - aova_network
    restart: unless-stopped

volumes:
  postgres_data:
  mongodb_data:
  minio_data:
  uploads_data:
  models_data:

networks:
  aova_network:
    driver: bridge
```

### 2. 后端Dockerfile

创建 `backend/Dockerfile`:

```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# 复制requirements
COPY requirements.txt .

# 安装Python依赖
RUN pip3 install --no-cache-dir -r requirements.txt

# 安装PyTorch（CUDA版本）
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 复制应用代码
COPY . .

# 下载模型（在构建时或首次运行时）
RUN mkdir -p /app/models

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

创建 `backend/Dockerfile.celery`:

```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

WORKDIR /app

RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    ffmpeg \
    libsm6 \
    libxext6 \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

COPY . .

CMD ["celery", "-A", "tasks.celery_app", "worker", "--loglevel=info"]
```

创建 `backend/requirements.txt`:

```txt
# Web框架
fastapi==0.109.0
uvicorn[standard]==0.27.0
pydantic==2.5.3
pydantic-settings==2.1.0

# 数据库
sqlalchemy==2.0.25
psycopg2-binary==2.9.9
pymongo==4.6.1

# 缓存和任务队列
redis==5.0.1
celery==5.3.6

# AI/ML
openai==1.10.0
anthropic==0.8.1
langchain==0.1.4
chromadb==0.4.22
transformers==4.37.0
diffusers==0.25.0
accelerate==0.26.1
safetensors==0.4.1

# 图像处理
opencv-python==4.9.0.80
Pillow==10.2.0
insightface==0.7.3

# 音频处理
edge-tts==6.1.9
pydub==0.25.1

# 视频处理
ffmpeg-python==0.2.0

# 工具
python-multipart==0.0.6
python-jose[cryptography]==3.3.0
passlib[bcrypt]==1.7.4
httpx==0.26.0
```

### 3. 前端Dockerfile

创建 `frontend/Dockerfile`:

```dockerfile
FROM node:20-alpine AS builder

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM node:20-alpine AS runner

WORKDIR /app

ENV NODE_ENV=production

COPY --from=builder /app/public ./public
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static

EXPOSE 3000

CMD ["node", "server.js"]
```

### 4. Nginx配置

创建 `nginx/nginx.conf`:

```nginx
events {
    worker_connections 1024;
}

http {
    upstream frontend {
        server frontend:3000;
    }

    upstream backend {
        server backend:8000;
    }

    # HTTP重定向到HTTPS
    server {
        listen 80;
        server_name your-domain.com;
        return 301 https://$server_name$request_uri;
    }

    # HTTPS配置
    server {
        listen 443 ssl http2;
        server_name your-domain.com;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;

        # SSL优化
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_ciphers HIGH:!aNULL:!MD5;
        ssl_prefer_server_ciphers on;

        # 前端
        location / {
            proxy_pass http://frontend;
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection 'upgrade';
            proxy_set_header Host $host;
            proxy_cache_bypass $http_upgrade;
        }

        # 后端API
        location /api/ {
            proxy_pass http://backend;
            proxy_http_version 1.1;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            
            # 超时设置（用于长时间运行的任务）
            proxy_connect_timeout 300s;
            proxy_send_timeout 300s;
            proxy_read_timeout 300s;
        }

        # 静态文件（视频、图片等）
        location /uploads/ {
            alias /app/uploads/;
            expires 30d;
            add_header Cache-Control "public, immutable";
        }

        # 文件大小限制
        client_max_body_size 100M;
    }
}
```

### 5. 环境变量配置

创建 `.env`:

```env
# 数据库
POSTGRES_PASSWORD=your_secure_password
MONGO_PASSWORD=your_secure_password

# API Keys
OPENAI_API_KEY=sk-your-openai-key
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key

# JWT
SECRET_KEY=your-very-secret-key-change-in-production

# MinIO
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=your_minio_password

# 应用配置
DEBUG=false
ALLOWED_HOSTS=your-domain.com
```

### 6. 启动部署

```bash
# 1. 克隆代码
git clone https://github.com/your-org/aova.git
cd aova

# 2. 配置环境变量
cp .env.example .env
nano .env  # 编辑配置

# 3. 创建必要目录
mkdir -p nginx/ssl uploads models

# 4. 生成SSL证书（使用Let's Encrypt）
# 或者使用自签名证书进行测试
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout nginx/ssl/key.pem -out nginx/ssl/cert.pem

# 5. 构建并启动服务
docker-compose up -d --build

# 6. 查看日志
docker-compose logs -f

# 7. 检查服务状态
docker-compose ps
```

---

## 方案2: Kubernetes部署（生产级）

### 1. Kubernetes配置文件

创建 `k8s/namespace.yaml`:

```yaml
apiVersion: v1
kind: Namespace
metadata:
  name: aova
```

创建 `k8s/postgres-deployment.yaml`:

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: postgres-pvc
  namespace: aova
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 50Gi
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: postgres
  namespace: aova
spec:
  replicas: 1
  selector:
    matchLabels:
      app: postgres
  template:
    metadata:
      labels:
        app: postgres
    spec:
      containers:
      - name: postgres
        image: postgres:15
        env:
        - name: POSTGRES_DB
          value: "aova_db"
        - name: POSTGRES_USER
          value: "aova"
        - name: POSTGRES_PASSWORD
          valueFrom:
            secretKeyRef:
              name: postgres-secret
              key: password
        ports:
        - containerPort: 5432
        volumeMounts:
        - name: postgres-storage
          mountPath: /var/lib/postgresql/data
      volumes:
      - name: postgres-storage
        persistentVolumeClaim:
          claimName: postgres-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: postgres
  namespace: aova
spec:
  selector:
    app: postgres
  ports:
  - port: 5432
    targetPort: 5432
```

创建 `k8s/backend-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: backend
  namespace: aova
spec:
  replicas: 3
  selector:
    matchLabels:
      app: backend
  template:
    metadata:
      labels:
        app: backend
    spec:
      containers:
      - name: backend
        image: your-registry/aova-backend:latest
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: backend-secret
              key: database-url
        - name: REDIS_URL
          value: "redis://redis:6379/0"
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: backend-secret
              key: openai-api-key
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
            nvidia.com/gpu: 1
          limits:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: backend
  namespace: aova
spec:
  selector:
    app: backend
  ports:
  - port: 8000
    targetPort: 8000
  type: ClusterIP
```

创建 `k8s/celery-worker-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: celery-worker
  namespace: aova
spec:
  replicas: 2
  selector:
    matchLabels:
      app: celery-worker
  template:
    metadata:
      labels:
        app: celery-worker
    spec:
      containers:
      - name: celery-worker
        image: your-registry/aova-celery:latest
        command: ["celery", "-A", "tasks.celery_app", "worker", "--loglevel=info"]
        env:
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: backend-secret
              key: database-url
        - name: REDIS_URL
          value: "redis://redis:6379/0"
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: backend-secret
              key: openai-api-key
        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "16Gi"
            cpu: "8"
            nvidia.com/gpu: 1
```

创建 `k8s/ingress.yaml`:

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: aova-ingress
  namespace: aova
  annotations:
    cert-manager.io/cluster-issuer: "letsencrypt-prod"
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
spec:
  ingressClassName: nginx
  tls:
  - hosts:
    - aova.your-domain.com
    secretName: aova-tls
  rules:
  - host: aova.your-domain.com
    http:
      paths:
      - path: /api
        pathType: Prefix
        backend:
          service:
            name: backend
            port:
              number: 8000
      - path: /
        pathType: Prefix
        backend:
          service:
            name: frontend
            port:
              number: 3000
```

### 2. 部署到Kubernetes

```bash
# 1. 创建namespace
kubectl apply -f k8s/namespace.yaml

# 2. 创建secrets
kubectl create secret generic postgres-secret \
  --from-literal=password='your-password' \
  -n aova

kubectl create secret generic backend-secret \
  --from-literal=database-url='postgresql://...' \
  --from-literal=openai-api-key='sk-...' \
  -n aova

# 3. 部署数据库
kubectl apply -f k8s/postgres-deployment.yaml
kubectl apply -f k8s/redis-deployment.yaml

# 4. 部署应用
kubectl apply -f k8s/backend-deployment.yaml
kubectl apply -f k8s/celery-worker-deployment.yaml
kubectl apply -f k8s/frontend-deployment.yaml

# 5. 配置Ingress
kubectl apply -f k8s/ingress.yaml

# 6. 查看状态
kubectl get pods -n aova
kubectl get services -n aova
```

---

## 监控与日志

### 1. Prometheus + Grafana监控

创建 `k8s/monitoring/prometheus-config.yaml`:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
  namespace: aova
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    
    scrape_configs:
      - job_name: 'backend'
        static_configs:
          - targets: ['backend:8000']
      
      - job_name: 'celery'
        static_configs:
          - targets: ['celery-exporter:9808']
```

### 2. ELK Stack日志收集

```bash
# 使用Filebeat收集日志
kubectl apply -f https://raw.githubusercontent.com/elastic/beats/7.17/deploy/kubernetes/filebeat-kubernetes.yaml
```

---

## 性能优化建议

### 1. 数据库优化

```sql
-- 创建索引
CREATE INDEX idx_avatars_user_id ON avatars(user_id);
CREATE INDEX idx_videos_user_id ON videos(user_id);
CREATE INDEX idx_videos_status ON videos(status);
CREATE INDEX idx_messages_conversation_id ON messages(conversation_id);

-- 启用连接池
-- 在SQLAlchemy中配置
engine = create_engine(
    DATABASE_URL,
    pool_size=20,
    max_overflow=0,
    pool_pre_ping=True
)
```

### 2. Redis缓存策略

```python
# 缓存常见问题的答案
CACHE_TTL = 3600  # 1小时

async def get_cached_response(query_hash: str):
    cached = await redis.get(f"response:{query_hash}")
    if cached:
        return json.loads(cached)
    return None

async def cache_response(query_hash: str, response: dict):
    await redis.setex(
        f"response:{query_hash}",
        CACHE_TTL,
        json.dumps(response)
    )
```

### 3. CDN配置

使用Cloudflare或AWS CloudFront加速静态资源：

```nginx
# Nginx配置CDN回源
location /uploads/ {
    add_header Cache-Control "public, max-age=31536000, immutable";
    add_header X-Content-Type-Options "nosniff";
}
```

---

## 备份策略

### 数据库备份脚本

创建 `scripts/backup.sh`:

```bash
#!/bin/bash

BACKUP_DIR="/backups"
DATE=$(date +%Y%m%d_%H%M%S)

# 备份PostgreSQL
docker exec aova_postgres pg_dump -U aova aova_db | gzip > "$BACKUP_DIR/postgres_$DATE.sql.gz"

# 备份MongoDB
docker exec aova_mongodb mongodump --archive | gzip > "$BACKUP_DIR/mongodb_$DATE.archive.gz"

# 备份上传文件
tar -czf "$BACKUP_DIR/uploads_$DATE.tar.gz" uploads/

# 保留最近30天的备份
find $BACKUP_DIR -name "*.gz" -mtime +30 -delete

echo "Backup completed: $DATE"
```

设置定时任务：

```bash
# 添加到crontab
crontab -e

# 每天凌晨2点备份
0 2 * * * /path/to/scripts/backup.sh
```

---

## 故障排查

### 常见问题

1. **GPU不可用**
```bash
# 检查NVIDIA驱动
nvidia-smi

# 检查Docker GPU支持
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

2. **Celery任务失败**
```bash
# 查看Celery日志
docker-compose logs celery_worker

# 清空任务队列
docker exec -it aova_redis redis-cli FLUSHDB
```

3. **数据库连接失败**
```bash
# 检查数据库状态
docker-compose ps postgres

# 测试连接
docker exec -it aova_postgres psql -U aova -d aova_db
```

---

## 安全加固

1. **使用强密码和密钥**
2. **配置防火墙规则**
3. **定期更新依赖**
4. **启用HTTPS**
5. **实施API rate limiting**
6. **定期审计日志**

---

## 完成！

恭喜！您已完成AOVA数字人导游系统的部署。

如有问题，请查阅：
- `TROUBLESHOOTING.md` - 故障排查指南
- `API_REFERENCE.md` - API文档
- GitHub Issues - 社区支持








