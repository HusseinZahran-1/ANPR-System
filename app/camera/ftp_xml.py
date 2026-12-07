"""Write the camera FTP XML structure from available ANPR evidence."""

from datetime import datetime
from xml.etree import ElementTree as ET


def camera_export_xml(capture_id: str, filename: str | None, result: dict,
                      captured: datetime, stamp: str, *, plate_filename: str | None = None) -> bytes:
    root = ET.Element("FTP")

    def fields(parent, **values):
        for name, value in values.items():
            ET.SubElement(parent, name).text = str(value) if value is not None else None

    def rectangle(parent, name, box):
        if box and len(box) == 4:
            x1, y1, x2, y2 = box
            fields(ET.SubElement(parent, name), X=x1, Y=y1,
                   width=x2 - x1, height=y2 - y1)

    reading = next(iter(result.get("ocr_results") or []), {})
    parts = reading.get("plate_parts") or {}
    plate = parts.get("full_text") or reading.get("text")
    detection = next(iter(result.get("detections") or []), {})
    vehicles = result.get("vehicles") or []
    vehicle = next((item for item in vehicles if 0 in (item.get("plate_indices") or [])), {})
    fields(root, ipAddress=None, ipv6Address=None, macAddress=None,
           dateTime=captured.isoformat(timespec="milliseconds"), licensePlate=plate,
           line=None, confidenceLevel=None, direction=None, plateType=None,
           plateColor=None, licenseBright=None)
    fields(root, **dict.fromkeys((
        "pilotsafebelt", "vicepilotsafebelt", "pilotsunvisor", "vicepilotsunvisor",
        "envprosign", "dangmark", "uphone", "pendant", "tissueBox", "frontChild",
        "label", "decoration", "smoking", "perfumeBox", "pdvs", "helmet", "pilotmask", "vicepilotMask",
        "plateCharBelieve", "speedLimit",
    )))
    fields(ET.SubElement(root, "illegalInfo"), illegalCode=None, illegalName=None,
           illegalDescription=None)
    kind = "" if vehicle.get("type_ambiguous") else vehicle.get("detection_class", "")
    fields(root, vehicleType="twoWheelVehicle" if kind == "motorcycle" else kind or None,
           featurePicFileName=None, detectDir=None, vehiclePosition=None,
           relaLaneDirectionType=None, detectType=None, barrierGateCtrlType=None,
           alarmDataType=None, dwIllegalTime=None)
    info = ET.SubElement(root, "vehicleInfo")
    fields(info, index=None, colorDepth=None, color=None, speed=None, length=None,
           vehicleLogoRecog=None, vehileSubLogoRecog=None, vehileModel=None)
    fields(ET.SubElement(info, "CarWindowFeature"), tempPlate=None, passCard=None, carCard=None)
    fields(ET.SubElement(info, "CarBodyFeature"), sparetire=None, rack=None,
           sunRoof=None, words=None, slagTruckCoverPlate=None)
    fields(info, vehicleUsage=None)
    pictures = ET.SubElement(root, "pictureInfoList")
    if plate_filename:
        fields(ET.SubElement(pictures, "pictureInfo"), fileName=plate_filename,
               type="licensePlatePicture", dataType=0, absTime=stamp)
    if filename:
        picture = ET.SubElement(pictures, "pictureInfo")
        fields(picture, fileName=filename, type="detectionPicture", dataType=0)
        rectangle(picture, "plateRect", detection.get("box"))
        rectangle(picture, "vehicelRect", vehicle.get("box"))
    fields(root, plateCategory=None, plateSize=None, UUID=capture_id,
           picNum=len(pictures), country=None)
    gps = ET.SubElement(root, "DeviceGPSInfo")
    fields(gps, longitudeType=None, latitudeType=None)
    for coordinate in ("Longitude", "Latitude"):
        fields(ET.SubElement(gps, coordinate), degree=None, minute=None, sec=None)
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
