# download machine_meta and batch_task -- the only files we need
url='http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces'

curl -O ${url}/machine_meta.tar.gz
curl -O ${url}/batch_task.tar.gz

tar -xzvf machine_meta.tar.gz
tar -xzvf batch_task.tar.gz

rm -rf machine_meta.tar.gz batch_task.tar.gz