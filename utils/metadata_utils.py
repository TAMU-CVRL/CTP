import json
import os
from pathlib import Path


def _matches_filters(record, filters):
	if not filters:
		return True
	return all(record.get(key) == value for key, value in filters.items())


def write_metadata_json(journal_path, metadata_path, metadata_header):
	temp_path = metadata_path.with_name(metadata_path.name + ".tmp")
	with open(temp_path, "w", encoding="utf-8") as output:
		output.write("{\n")
		for key, value in metadata_header.items():
			rendered = json.dumps(value, indent=2, ensure_ascii=False)
			rendered = rendered.replace("\n", "\n  ")
			output.write(f"  {json.dumps(key)}: {rendered},\n")

		output.write('  "triplets": [\n')
		first = True
		with open(journal_path, "r", encoding="utf-8") as journal:
			for line in journal:
				if not line.strip():
					continue
				record = json.loads(line)
				rendered = json.dumps(record, indent=2, ensure_ascii=False)
				rendered = "    " + rendered.replace("\n", "\n    ")
				if not first:
					output.write(",\n")
				output.write(rendered)
				first = False
		output.write("\n  ]\n}\n")
		output.flush()
		os.fsync(output.fileno())
	os.replace(temp_path, metadata_path)


def write_training_jsonl(
	journal_path,
	jsonl_path,
	fields,
	optional_fields=("caption",),
	filters=None
):
	temp_path = jsonl_path.with_name(jsonl_path.name + ".tmp")
	with open(journal_path, "r", encoding="utf-8") as source, \
			open(temp_path, "w", encoding="utf-8") as output:
		for line_number, line in enumerate(source, start=1):
			if not line.strip():
				continue
			record = json.loads(line)
			if not _matches_filters(record, filters):
				continue
			missing = [field for field in fields if field not in record]
			if missing:
				raise KeyError(
					f"Missing training fields at journal line {line_number}: {missing}"
				)
			training_record = {field: record[field] for field in fields}
			for field in optional_fields:
				if field in record:
					training_record[field] = record[field]
			output.write(json.dumps(training_record, ensure_ascii=False) + "\n")
		output.flush()
		os.fsync(output.fileno())
	os.replace(temp_path, jsonl_path)


def export_training_jsonl(
	metadata_json_path,
	output_jsonl_path,
	fields=("label", "image_path", "lidar_path"),
	optional_fields=("caption",),
	filters=None,
	overwrite=False
):
	metadata_path = Path(metadata_json_path).resolve()
	output_path = Path(output_jsonl_path).resolve()
	if output_path.exists() and not overwrite:
		raise FileExistsError(f"Output already exists: {output_path}")

	with open(metadata_path, "r", encoding="utf-8") as source:
		metadata = json.load(source)
	triplets = metadata.get("triplets")
	if not isinstance(triplets, list):
		raise ValueError("Metadata JSON must contain a 'triplets' list.")

	temp_path = output_path.with_name(output_path.name + ".tmp")
	with open(temp_path, "w", encoding="utf-8") as output:
		for index, record in enumerate(triplets):
			if not _matches_filters(record, filters):
				continue
			missing = [field for field in fields if field not in record]
			if missing:
				raise KeyError(
					f"Missing training fields at triplet {index}: {missing}"
				)
			training_record = {field: record[field] for field in fields}
			for field in optional_fields:
				if field in record:
					training_record[field] = record[field]
			output.write(json.dumps(training_record, ensure_ascii=False) + "\n")
		output.flush()
		os.fsync(output.fileno())
	os.replace(temp_path, output_path)


def sync_jsonl_fields_to_metadata(
	metadata_json_path,
	jsonl_path,
	fields=("caption",),
	key="image_path",
	top_level_updates=None,
	clear_unmatched_fields=False
):
	metadata_path = Path(metadata_json_path).resolve()
	jsonl_path = Path(jsonl_path).resolve()

	with open(metadata_path, "r", encoding="utf-8") as source:
		metadata = json.load(source)
	triplets = metadata.get("triplets")
	if not isinstance(triplets, list):
		raise ValueError("Metadata JSON must contain a 'triplets' list.")

	updates = {}
	with open(jsonl_path, "r", encoding="utf-8") as source:
		for line_number, line in enumerate(source, start=1):
			if not line.strip():
				continue
			record = json.loads(line)
			if key not in record:
				raise KeyError(f"Missing key '{key}' at JSONL line {line_number}.")
			if record[key] in updates:
				raise ValueError(f"Duplicate JSONL key: {record[key]}")
			updates[record[key]] = record

	metadata_by_key = {}
	for index, triplet in enumerate(triplets):
		if key not in triplet:
			raise KeyError(f"Missing key '{key}' at metadata triplet {index}.")
		if triplet[key] in metadata_by_key:
			raise ValueError(f"Duplicate metadata key: {triplet[key]}")
		metadata_by_key[triplet[key]] = triplet
		if clear_unmatched_fields:
			for field in fields:
				triplet.pop(field, None)

	for record_key, update in updates.items():
		if record_key not in metadata_by_key:
			raise KeyError(f"No metadata record for JSONL key: {record_key}")
		triplet = metadata_by_key[record_key]
		for field in fields:
			if field not in update:
				raise KeyError(f"Missing synchronized field '{field}': {record_key}")
			triplet[field] = update[field]

	if top_level_updates:
		metadata.update(top_level_updates)

	temp_path = metadata_path.with_name(metadata_path.name + ".tmp")
	with open(temp_path, "w", encoding="utf-8") as output:
		json.dump(metadata, output, indent=2, ensure_ascii=False)
		output.write("\n")
		output.flush()
		os.fsync(output.fileno())
	os.replace(temp_path, metadata_path)
