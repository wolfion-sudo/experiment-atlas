"""Experiment Atlas — 실험 데이터 기반 예측·불확실성 분석·다음 실험 추천.

모듈 구성 (서로 독립적으로 테스트 가능):
    data        CSV 읽기, 검증, 전처리, 통계량
    model       Gaussian Process 회귀, 교차검증
    recommend   Bayesian Optimization 획득 함수와 다음 실험 추천
    insight     예측 최적점, 검증 요약, 추천 근거
    history     측정 결과 추가와 이력 (Human-in-the-loop)
    virtual_lab 합성 공정과 가상 실험 캠페인, 무작위 탐색
    benchmark   Bayesian Optimization 대 무작위 탐색 비교
    report      Markdown 연구 보고서
    viz, viz_lab  Plotly 그림
    synthetic   합성 예제 데이터 생성기 (실제 실험 데이터 아님)
"""

__version__ = "1.0.0"
