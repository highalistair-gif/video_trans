import requests

# 1. 填入你的信息
API_KEY = "sk-avhihtupnyrhpnuadgmgyjdnwtlnkpkcvdyytyclbduzjbwf"
FILE_PATH = "P78_1_mp3.mp3" # 比如 /Users/gao/Download/test.mp3

url = "https://api.siliconflow.cn/v1/audio/transcriptions"

payload = {
    "model": "FunAudioLLM/SenseVoiceSmall", # 硅基流动的语音转文字主力模型
}

files = {
    "file": open(FILE_PATH, "rb")
}

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

# 2. 发送请求
response = requests.post(url, data=payload, files=files, headers=headers)

# 3. 打印结果
print(response.json()['text'])