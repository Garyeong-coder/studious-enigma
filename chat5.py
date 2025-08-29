# 필요한 패키지 설치
# pip install tavily-python google-generativeai langchain-google-genai

import json
from tavily import TavilyClient
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI

# API 키 설정
TAVILY_API_KEY = "your-tavily-api-key"
GEMINI_API_KEY = "your-gemini-api-key"

# === 기존 OpenAI 코드 (주석 처리) ===
# from langchain.adapters.openai import convert_openai_messages
# from langchain_openai import ChatOpenAI
# llm = ChatOpenAI(model="gpt-4o")

# === Gemini로 변경된 코드 ===
# Gemini 설정 (두 가지 방법)

# 방법 1: 직접 Google GenerativeAI 사용
genai.configure(api_key=GEMINI_API_KEY)
direct_model = genai.GenerativeModel('gemini-1.5-pro')

# 방법 2: LangChain의 ChatGoogleGenerativeAI 사용 (OpenAI와 유사한 인터페이스)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.3,
    convert_system_message_to_human=True
)

# TavilyClient 설정
client = TavilyClient(api_key=TAVILY_API_KEY)

# Step 1. 질문에 대한 자료를 TavilyClient로 가져오기
query = "현대자동차 미국 시장 2025년 전망"

content = client.search(
    query,
    include_raw_content=True,
    search_depth="advanced"
)["results"]

print("=== 검색 결과 ===")
print(f"총 {len(content)}개의 결과를 찾았습니다.")
for i, result in enumerate(content, 1):
    print(f"{i}. {result.get('title', 'No Title')}")
    print(f"   URL: {result.get('url', 'No URL')}")
    print(f"   내용: {result.get('content', '')[:200]}...")
    print()

# === Step 2. Gemini로 검색 결과 분석 ===

# 검색 결과를 텍스트로 변환
search_context = ""
for i, result in enumerate(content, 1):
    title = result.get('title', '')
    url = result.get('url', '')
    content_text = result.get('content', '')
    raw_content = result.get('raw_content', '')

    search_context += f"""
=== 자료 {i} ===
제목: {title}
출처: {url}
내용: {content_text}
원문: {raw_content[:500] if raw_content else ''}
"""

# 방법 1: 직접 Gemini 사용
print("\n=== 방법 1: 직접 Gemini 분석 ===")
direct_prompt = f"""
다음은 "현대자동차 미국 시장 2025년 전망"에 대한 검색 결과입니다:

{search_context}

위 정보를 바탕으로 현대자동차의 2025년 미국 시장 전망을 다음 관점에서 분석해주세요:

1. **시장 점유율 전망**: 현재 위치와 2025년 목표
2. **주요 전략**: EV 전환, 신차 출시 계획 등
3. **경쟁 환경**: 주요 경쟁사 대비 현대차의 위치
4. **도전 과제**: 직면한 주요 리스크와 해결 방안
5. **성장 동력**: 핵심 성공 요인들

구체적인 데이터와 전문가 의견을 인용하여 설명해주세요.
"""

direct_response = direct_model.generate_content(direct_prompt)
print(direct_response.text)

# 방법 2: LangChain ChatGoogleGenerativeAI 사용 (OpenAI와 유사한 방식)
print("\n" + "="*60 + "\n")
print("=== 방법 2: LangChain Gemini 분석 ===")

from langchain.schema import HumanMessage, SystemMessage

# OpenAI의 convert_openai_messages와 유사한 기능 (Gemini용)
def convert_to_gemini_messages(openai_messages):
    """OpenAI 메시지 형식을 Gemini용 LangChain 메시지로 변환"""
    converted_messages = []

    for message in openai_messages:
        role = message.get("role", "user")
        content = message.get("content", "")

        if role == "system":
            converted_messages.append(SystemMessage(content=content))
        elif role == "user":
            converted_messages.append(HumanMessage(content=content))
        # assistant 메시지는 일반적으로 응답에서 처리

    return converted_messages

# OpenAI 스타일의 메시지 정의
openai_style_messages = [
    {
        "role": "system",
        "content": "당신은 자동차 산업 전문 분석가입니다. 제공된 정보를 바탕으로 정확하고 객관적인 분석을 제공해주세요."
    },
    {
        "role": "user",
        "content": f"""
다음 검색 자료를 바탕으로 현대자동차의 2025년 미국 시장 전망을 분석해주세요:

{search_context}

분석 요청사항:
- 판매량 및 시장점유율 전망
- 전기차 전환 전략의 성공 가능성
- 주요 경쟁사 대비 경쟁력
- 투자 관점에서의 평가
"""
    }
]

# 메시지 변환 및 Gemini로 분석
gemini_messages = convert_to_gemini_messages(openai_style_messages)
langchain_response = llm.invoke(gemini_messages)

print("LangChain Gemini 분석 결과:")
print(langchain_response.content)

# === Step 3. 구조화된 응답 생성 ===
print("\n" + "="*60 + "\n")
print("=== 구조화된 JSON 응답 생성 ===")

json_prompt = f"""
검색 결과를 바탕으로 현대자동차 미국 시장 2025년 전망을 다음 JSON 형식으로 정리해주세요:

{search_context}

응답 형식:
{{
    "company": "현대자동차",
    "market": "미국",
    "year": 2025,
    "market_share": {{
        "current": "현재 점유율",
        "projected": "2025년 목표 점유율"
    }},
    "key_strategies": ["전략1", "전략2", "전략3"],
    "electric_vehicle_plan": {{
        "models": ["출시 예정 EV 모델들"],
        "investment": "투자 규모",
        "timeline": "출시 일정"
    }},
    "challenges": ["도전과제1", "도전과제2"],
    "opportunities": ["기회요인1", "기회요인2"],
    "expert_opinion": "전문가들의 주요 의견 요약"
}}
"""

json_response = direct_model.generate_content(json_prompt)
print("구조화된 분석 결과:")
print(json_response.text)

# === 원본 검색 결과 저장 ===
print(f"\n=== 검색 결과 저장 ===")
with open('hyundai_us_market_2025.json', 'w', encoding='utf-8') as f:
    json.dump({
        "query": query,
        "timestamp": "2025-08-27",
        "results": content
    }, f, ensure_ascii=False, indent=2)

print("검색 결과가 'hyundai_us_market_2025.json'에 저장되었습니다.")
print(f"총 처리된 검색 결과: {len(content)}개")