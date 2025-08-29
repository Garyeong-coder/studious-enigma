import google.generativeai as genai
from dotenv import load_dotenv
import os
import requests
from PIL import Image
from io import BytesIO

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")  # 환경 변수에서 API 키를 가져오기
genai.configure(api_key=api_key)

# 이미지 URL에서 이미지 가져오기
image_url = "https://images.unsplash.com/photo-1736264335247-8ec5664c8328?q=80&w=1887&auto=format&fit=crop&ixlib=rb-4.0.3&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D"

# URL에서 이미지 다운로드
response_img = requests.get(image_url)
image = Image.open(BytesIO(response_img.content))

# Gemini Vision 모델 초기화
model = genai.GenerativeModel('gemini-2.5-pro')

# 텍스트와 이미지를 함께 전달
prompt = "이 이미지에 대해 설명해주세요."

response = model.generate_content([prompt, image])

print(response.text)