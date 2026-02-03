wget https://github.com/CERN/TIGRE/archive/refs/tags/v3.0.tar.gz
tar -xzvf v3.0.tar.gz
rm v3.0.tar.gz
docker build -t fastnaf:latest .
rm -rf TIGRE-3.0