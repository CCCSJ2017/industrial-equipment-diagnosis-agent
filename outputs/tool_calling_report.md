# Tool Calling 评测结果

- 类型：offline_tool_contract
- Provider/Model：deterministic_local_policy / deterministic_local_policy
- 案例数：12
- 必需工具覆盖率：100.0%
- 参数正确率：100.0%
- 工具执行成功率：100.0%
- 模型受保护规划率：N/A
- 规划失败回退率：N/A
- 平均/P95 延迟：62.81 / 73.90 ms

| Case | 期望工具 | 实际工具 | 参数 | 状态 |
|---|---|---|---|---|
| TC001 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | completed |
| TC002 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | safety_guidance |
| TC003 | search_equipment_knowledge | search_equipment_knowledge, get_equipment_status | ✅ | safety_guidance |
| TC004 | search_equipment_knowledge | search_equipment_knowledge | ✅ | completed |
| TC005 | get_equipment_status | search_equipment_knowledge, get_equipment_status | ✅ | safety_guidance |
| TC006 | get_equipment_status | search_equipment_knowledge, get_equipment_status | ✅ | safety_guidance |
| TC007 | query_maintenance_history | search_equipment_knowledge, query_maintenance_history | ✅ | safety_guidance |
| TC008 | query_maintenance_history | lookup_alarm_code, search_equipment_knowledge, query_maintenance_history | ✅ | safety_guidance |
| TC009 | query_maintenance_history | search_equipment_knowledge, query_maintenance_history | ✅ | safety_guidance |
| TC010 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | safety_guidance |
| TC011 | search_equipment_knowledge | search_equipment_knowledge | ✅ | safety_guidance |
| TC012 | lookup_alarm_code, search_equipment_knowledge | lookup_alarm_code, search_equipment_knowledge | ✅ | safety_guidance |
