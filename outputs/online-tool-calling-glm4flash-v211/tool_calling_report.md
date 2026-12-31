# Tool Calling 评测结果

- 类型：online_model_tool_calling
- Provider/Model：zhipu / glm-4-flash
- 案例数：12
- 必需工具覆盖率：100.0%
- 参数正确率：100.0%
- 工具执行成功率：100.0%
- 模型受保护规划率：100.0%
- 规划失败回退率：0.0%
- 规划请求错误率：0.0%
- 超时/异常：0 / 0
- 工具调用/模型选择步数/护栏补齐：23 / 12 / 11 次（10 例）
- 平均/P95 延迟：25741.07 / 37778.50 ms

| Case | 期望工具 | 实际工具 | 参数 | 规划 | 错误 |
|---|---|---|---|---|---|
| TC001 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC002 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC003 | search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC004 | search_equipment_knowledge | search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC005 | get_equipment_status | get_equipment_status, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC006 | get_equipment_status | get_equipment_status, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC007 | query_maintenance_history | query_maintenance_history, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC008 | query_maintenance_history | lookup_alarm_code, query_maintenance_history, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC009 | query_maintenance_history | query_maintenance_history, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC010 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC011 | search_equipment_knowledge | search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
| TC012 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | guarded_model_function_calling | — |
