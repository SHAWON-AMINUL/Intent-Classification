"""The official DIU scholarship and fee calculator tool."""

from __future__ import annotations

from decimal import Decimal
import json
from typing import Any, Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from app.rag.program_catalog import COURSE_NAMES_BY_ID

_CALCULATOR_URL = "https://api.diu.ac/public/admission/course-fee-calculation"
_MINIMUM_URL = "https://api.diu.ac/public/admission/generale-student-minimum-cgpa"
_PROGRAMS_URL = "https://api.diu.ac/public/admission/generale-student-program"
_TIMEOUT_SECONDS = 12.0
_API_HEADERS = {
    "Accept": "application/json,text/plain,*/*",
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://diu.ac/scholarships",
}


class ScholarshipCalculatorError(RuntimeError):
    """The live DIU calculator did not return a usable result."""


def _decimal(value: Any) -> Decimal:
    try:
        result = Decimal(str(value).replace(",", ""))
    except (ArithmeticError, ValueError):
        raise ScholarshipCalculatorError("The DIU calculator returned invalid numeric data.") from None
    if not result.is_finite():
        raise ScholarshipCalculatorError("The DIU calculator returned invalid numeric data.")
    return result


async def _execute_calculator(arguments: dict[str, Any]) -> dict[str, Any]:
    result = await diu_scholarship_calculator.ainvoke(arguments)
    if not isinstance(result, dict):
        raise ScholarshipCalculatorError("The DIU calculator returned invalid data.")
    return result


async def _get_json(client: httpx.AsyncClient, url: str, params: dict[str, Any] | None = None) -> Any:
    try:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        raise ScholarshipCalculatorError("The DIU calculator is unavailable or returned invalid data.") from None


@tool("diu_scholarship_calculator")
async def diu_scholarship_calculator(
    program_id: int,
    ssc_result: float | None = None,
    hsc_result: float | None = None,
    sex: Literal["male", "female"] | None = None,
) -> dict[str, Any]:
    """Calculate DIU's current fees and result-based scholarship from its official calculator."""
    async with httpx.AsyncClient(
        timeout=_TIMEOUT_SECONDS,
        headers=_API_HEADERS,
    ) as client:
        programs = await _get_json(client, _PROGRAMS_URL)
        if not isinstance(programs, list):
            raise ScholarshipCalculatorError("The DIU calculator returned invalid course data.")
        expected_name = COURSE_NAMES_BY_ID.get(program_id)
        course = next(
            (
                item
                for item in programs
                if isinstance(item, dict) and item.get("id") == program_id
            ),
            None,
        )
        if (
            expected_name is None
            or course is None
            or course.get("name") != expected_name
        ):
            raise ScholarshipCalculatorError("The DIU course catalog no longer matches the configured program.")

        if course.get("type") == "special":
            offer_fee = _decimal(course.get("offer_course_fee"))
            return {
                "status": "fixed_fee",
                "program": course,
                "totalCostAfterScholarship": str(offer_fee),
            }
        if ssc_result is None or hsc_result is None or sex is None:
            raise ScholarshipCalculatorError(
                "The DIU calculator requires SSC, HSC/Diploma, and gender inputs."
            )

        minimum = await _get_json(client, f"{_MINIMUM_URL}/{program_id}")
        if not isinstance(minimum, dict):
            raise ScholarshipCalculatorError("The DIU calculator returned invalid minimum-GPA data.")
        try:
            minimum_ssc = _decimal(minimum["m_ssc"])
            minimum_hsc = _decimal(minimum["m_hsc"])
        except KeyError:
            raise ScholarshipCalculatorError("The DIU calculator returned invalid minimum-GPA data.") from None

        ssc = _decimal(ssc_result)
        hsc = _decimal(hsc_result)
        if ssc < minimum_ssc or hsc < minimum_hsc:
            return {
                "status": "below_minimum",
                "minimum_ssc": str(minimum_ssc),
                "minimum_hsc": str(minimum_hsc),
            }

        payload = await _get_json(
            client,
            _CALCULATOR_URL,
            {
                "type": "general",
                "program_id": program_id,
                "ssc_result": str(ssc),
                "hsc_result": str(hsc),
                "sex": sex,
            },
        )

    if not isinstance(payload, dict) or not isinstance(payload.get("program"), dict):
        raise ScholarshipCalculatorError("The DIU calculator returned an incomplete result.")
    if payload["program"].get("id") != program_id:
        raise ScholarshipCalculatorError("The DIU calculator returned a different program.")
    required = ("scholarshipAmount", "totalCostAfterScholarship", "perSemesterFee")
    if any(payload.get(key) is None for key in required):
        raise ScholarshipCalculatorError("The DIU calculator returned an incomplete result.")
    for key in required:
        _decimal(payload[key])
    for key in ("course_fee", "admission_fee"):
        if payload["program"].get(key) is not None:
            _decimal(payload["program"][key])
    return {"status": "calculated", **payload}


async def call_scholarship_tool(llm: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute the official calculator.

    With SCHOLARSHIP_TOOL_VIA_LLM off (the default) the verified arguments go
    straight to the calculator: the model could only echo them back, and the
    check below rejected any change anyway, so its round-trip was pure delay.
    """
    from app.config import settings

    if not settings.SCHOLARSHIP_TOOL_VIA_LLM:
        try:
            return await _execute_calculator(arguments)
        except ScholarshipCalculatorError:
            raise
        except Exception:
            raise ScholarshipCalculatorError("The DIU calculator tool could not be completed.") from None
    try:
        bound = llm.bind_tools([diu_scholarship_calculator], tool_choice="any")
        response = await bound.ainvoke(
            [
                SystemMessage(
                    content=(
                        "Call the DIU calculator tool exactly once with the verified "
                        "arguments provided by the user message. Do not change any value "
                        "and do not answer in text."
                    )
                ),
                HumanMessage(content=json.dumps(arguments, ensure_ascii=True)),
            ]
        )
        calls = response.tool_calls
    except Exception:
        raise ScholarshipCalculatorError("The DIU calculator tool call could not be completed.") from None

    if len(calls) != 1 or calls[0].get("name") != diu_scholarship_calculator.name:
        raise ScholarshipCalculatorError("The DIU calculator tool call was not returned.")

    tool_arguments = calls[0].get("args", {})
    if not isinstance(tool_arguments, dict) or set(tool_arguments) != set(arguments):
        raise ScholarshipCalculatorError("The DIU calculator tool returned invalid inputs.")
    try:
        same = (
            int(tool_arguments["program_id"]) == int(arguments["program_id"])
            and (
                tool_arguments["ssc_result"] is None
                and arguments["ssc_result"] is None
                or _decimal(tool_arguments["ssc_result"])
                == _decimal(arguments["ssc_result"])
            )
            and (
                tool_arguments["hsc_result"] is None
                and arguments["hsc_result"] is None
                or _decimal(tool_arguments["hsc_result"])
                == _decimal(arguments["hsc_result"])
            )
            and tool_arguments["sex"] == arguments["sex"]
        )
    except (KeyError, ArithmeticError, TypeError, ValueError):
        same = False
    if not same:
        raise ScholarshipCalculatorError("The DIU calculator tool changed the verified inputs.")
    try:
        result = await _execute_calculator(arguments)
    except ScholarshipCalculatorError:
        raise
    except Exception:
        raise ScholarshipCalculatorError("The DIU calculator tool could not be completed.") from None
    return result
