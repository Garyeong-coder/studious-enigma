import google.generativeai as genai
from datetime import datetime
import pytz
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

def get_current_time(timezone: str = 'Asia/Seoul'):
    """해당 타임존의 날짜와 시간을 반환합니다."""
    try:
        tz = pytz.timezone(timezone)  # 타임존 설정
        now = datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        now_timezone = f'{now} {timezone}'
        print(f"Function executed: {now_timezone}")
        return now_timezone
    except Exception as e:
        error_msg = f"타임존 오류: {str(e)}"
        print(error_msg)
        return error_msg

# Function declaration 정의 (올바른 방식)
get_time_function = genai.protos.FunctionDeclaration(
    name="get_current_time",
    description="지정된 타임존의 현재 날짜와 시간을 반환합니다.",
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={
            "timezone": genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description="타임존 (예: 'Asia/Seoul', 'America/New_York', 'Europe/London')"
            )
        },
        required=["timezone"]
    )
)

# Tool 생성
time_tool = genai.protos.Tool(
    function_declarations=[get_time_function]
)

# 모델 초기화
model = genai.GenerativeModel(
    'gemini-2.0-flash-exp',  # 올바른 모델명 사용
    tools=[time_tool]
)

def handle_function_calls(response, user_input):
    """Function call이 있는 응답을 처리"""
    try:
        # Function call 확인
        if (response.candidates and
            response.candidates[0].content.parts and
            hasattr(response.candidates[0].content.parts[0], 'function_call')):

            function_call = response.candidates[0].content.parts[0].function_call
            function_name = function_call.name
            function_args = dict(function_call.args)

            print(f"Function 호출: {function_name}")
            print(f"Arguments: {function_args}")

            # 함수 실행
            if function_name == "get_current_time":
                result = get_current_time(function_args.get('timezone', 'Asia/Seoul'))
            else:
                result = f"알 수 없는 함수: {function_name}"

            # Function response 생성
            function_response = genai.protos.FunctionResponse(
                name=function_name,
                response={"result": result}
            )

            # 새로운 content로 다시 요청
            new_parts = [
                genai.protos.Part(text=user_input),
                genai.protos.Part(function_call=function_call),
                genai.protos.Part(function_response=function_response)
            ]

            new_content = genai.protos.Content(parts=new_parts)

            # 최종 응답 생성
            final_response = model.generate_content([new_content])
            return final_response.text if final_response.text else f"결과: {result}"

        else:
            # 일반 텍스트 응답
            return response.text if response.text else "응답을 생성할 수 없습니다."

    except Exception as e:
        print(f"Function call 처리 중 오류: {e}")
        return f"처리 중 오류가 발생했습니다: {e}"

def test_function_calling():
    """Function Calling 테스트"""
    print("=== Function Calling 테스트 ===")

    test_questions = [
        "뉴욕의 현재 시간을 알려주세요.",
        "서울의 현재 시간은?",
        "도쿄 시간을 확인해주세요.",
        "런던 현재 시간이 궁금해요."
    ]

    for prompt in test_questions:
        try:
            print(f"\n사용자 질문: {prompt}")
            response = model.generate_content(prompt)

            # Function call 처리
            final_answer = handle_function_calls(response, prompt)
            print(f"AI 응답: {final_answer}")

        except Exception as e:
            print(f"오류 발생: {e}")

def interactive_chat():
    """대화형 Function Calling 테스트"""
    print("\n=== 대화형 Function Calling ===")
    print("다양한 타임존의 시간을 물어보세요!")
    print("예시: '서울 시간', '뉴욕 현재 시간은?', '도쿄 시간 알려줘'")
    print("종료하려면 'exit'를 입력하세요.")

    while True:
        user_input = input("\n사용자: ")

        if user_input.lower() == 'exit':
            break

        try:
            response = model.generate_content(user_input)

            # Function call 처리
            final_answer = handle_function_calls(response, user_input)
            print(f"AI: {final_answer}")

        except Exception as e:
            print(f"오류 발생: {e}")

def test_direct_function():
    """직접 함수 호출 테스트"""
    print("=== 직접 함수 호출 테스트 ===")

    timezones = [
        'Asia/Seoul',
        'America/New_York',
        'Asia/Tokyo',
        'Europe/London',
        'Australia/Sydney'
    ]

    for tz in timezones:
        print(f"{tz}: ", end="")
        get_current_time(tz)

if __name__ == '__main__':
    # 직접 함수 호출 테스트
    test_direct_function()

    # Function Calling 테스트
    test_function_calling()

    # 대화형 테스트
    interactive_chat()

    print("\n프로그램 종료")