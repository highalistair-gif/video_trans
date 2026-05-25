import requests

url = "https://api.siliconflow.cn/v1/models"
headers = {"Authorization": "Bearer sk-avhihtupnyrhpnuadgmgyjdnwtlnkpkcvdyytyclbduzjbwf"}

response = requests.get(url, headers=headers)
models = response.json()
# 过滤出包含 'vl' 字符的模型，这些通常是支持视觉的
vl_models = [m['id'] for m in models['data'] if 'vl' in m['id'].lower()]
print(vl_models)