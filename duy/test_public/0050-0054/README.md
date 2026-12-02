Cách lấy api key:
- Truy cập https://openrouter.ai/x-ai/grok-4.1-fast/api
- Chọn "Create API key"
- Copy API key bạn vừa nhận được
Cách sử dụng file python:
- Bạn được nhận một file gồm 5 thư mục có format xxxx với xxxx là 5 số liên tiếp
- Với mỗi xxxx, thực hiện thao tác sau:
+ Vào terminal, gõ theo format: 

python3 <your python file directory> --shard <xxxx> --api-key <your API key>

Note: Nếu bạn chưa cài package thì vào terminal gõ:

pip install requests beautifulsoup4 tqdm