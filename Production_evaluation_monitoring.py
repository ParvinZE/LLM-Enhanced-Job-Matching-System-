import time
import json
from datetime import datetime
from collections import defaultdict
import pandas as pd

class ProductionMonitor:
    """Monitor LLM extraction and retrieval performance in production"""
    
    def __init__(self, log_file='metrics.jsonl'):
        self.log_file = log_file
        self.metrics_buffer = []
        
    def log_extraction(self, job_id, result, elapsed_time, error=None):
        """Log individual extraction event"""
        # Handle case where result is None (error occurred)
        if result is None or error is not None:
            event = {
                'timestamp': datetime.now().isoformat(),
                'type': 'extraction',
                'job_id': job_id,
                'completeness': 0.0,
                'confidence': 0.0,
                'latency_seconds': elapsed_time,
                'error': str(error) if error else 'Unknown error',
                'num_technical_skills': 0,
                'num_soft_skills': 0
            }
        else:
            completeness = sum([
                bool(result.technical_skills),
                bool(result.soft_skills),
                bool(result.requirements),
                bool(result.responsibilities),
                bool(result.experience_level)
            ]) / 5.0

            event = {
                'timestamp': datetime.now().isoformat(),
                'type': 'extraction',
                'job_id': job_id,
                'completeness': completeness,
                'confidence': result.extraction_confidence,
                'latency_seconds': elapsed_time,
                'error': None,
                'num_technical_skills': len(result.technical_skills),
                'num_soft_skills': len(result.soft_skills)
            }

        self._write_event(event)
        return event
    
    def log_query(self, query_text, num_results, elapsed_time, filters=None):
        """Log search query event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': 'query',
            'query_text': query_text[:100],  # Truncate for privacy
            'num_results': num_results,
            'latency_ms': elapsed_time * 1000,
            'filters': filters
        }

        self._write_event(event)
        return event

    def log_retrieval_test(self, skill, hit, rank):
        """Log retrieval quality test (Hit@k, MRR)"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': 'retrieval_test',
            'skill': skill,
            'hit': hit,  # 1 if found, 0 if not
            'rank': rank if hit else None,  # Rank where found (1-10)
            'reciprocal_rank': (1.0 / rank) if hit else 0.0
        }

        self._write_event(event)
        return event
    
    def log_bias_detection(self, job_id, bias_level, severity, flagged_terms):
        """Log bias detection event"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'type': 'bias_detection',
            'job_id': job_id,
            'bias_level': bias_level,
            'severity': severity,
            'flagged_terms': flagged_terms,
            'action': 'quarantine' if severity == 'high' else 'approved'
        }
        
        self._write_event(event)
        return event
    
    def _write_event(self, event):
        """Write event to log file"""
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(event) + '\n')
    
    def get_hourly_stats(self, hours=24):
        """Calculate statistics over last N hours"""
        try:
            df = pd.read_json(self.log_file, lines=True)
        except (FileNotFoundError, ValueError):
            return {'extraction': pd.DataFrame(), 'query': pd.DataFrame(), 'bias': pd.DataFrame()}

        if df.empty:
            return {'extraction': pd.DataFrame(), 'query': pd.DataFrame(), 'bias': pd.DataFrame()}

        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.floor('H')

        # Filter to last N hours
        cutoff = datetime.now() - pd.Timedelta(hours=hours)
        df = df[df['timestamp'] > cutoff]

        # Aggregate by hour - only if data exists
        extractions = df[df['type'] == 'extraction']
        if not extractions.empty:
            extraction_stats = extractions.groupby('hour').agg({
                'completeness': 'mean',
                'confidence': 'mean',
                'latency_seconds': 'mean',
                'error': lambda x: x.notna().sum() / len(x)
            }).round(3)
        else:
            extraction_stats = pd.DataFrame()

        queries = df[df['type'] == 'query']
        if not queries.empty:
            query_stats = queries.groupby('hour').agg({
                'latency_ms': 'mean',
                'num_results': 'mean'
            }).round(2)
        else:
            query_stats = pd.DataFrame()

        bias_events = df[df['type'] == 'bias_detection']
        if not bias_events.empty:
            bias_stats = bias_events.groupby('hour').agg({
                'severity': lambda x: (x == 'high').sum() / len(x)
            }).round(3)
        else:
            bias_stats = pd.DataFrame()

        return {
            'extraction': extraction_stats,
            'query': query_stats,
            'bias': bias_stats
        }
    
    def check_alerts(self):
        """Check if any metrics exceed alert thresholds"""
        stats = self.get_hourly_stats(hours=1)  # Last hour

        alerts = []

        # Check extraction metrics
        if 'extraction' in stats and not stats['extraction'].empty:
            latest = stats['extraction'].iloc[-1]

            if latest['error'] > 0.05:
                alerts.append(f"High error rate: {latest['error']:.1%}")

            if latest['latency_seconds'] > 10:
                alerts.append(f"High latency: {latest['latency_seconds']:.1f}s")

            if latest['completeness'] < 0.70:
                alerts.append(f"Low completeness: {latest['completeness']:.1%}")

        return alerts

    def get_summary_stats(self):
        """Get overall summary statistics from all logged events"""
        try:
            df = pd.read_json(self.log_file, lines=True)
        except (FileNotFoundError, ValueError):
            return None

        if df.empty:
            return None

        df['timestamp'] = pd.to_datetime(df['timestamp'])

        summary = {
            'total_events': len(df),
            'start_time': df['timestamp'].min(),
            'end_time': df['timestamp'].max()
        }

        # Extraction stats
        extractions = df[df['type'] == 'extraction']
        if not extractions.empty:
            summary['extraction'] = {
                'total': len(extractions),
                'avg_completeness': extractions['completeness'].mean(),
                'avg_confidence': extractions['confidence'].mean(),
                'avg_latency_seconds': extractions['latency_seconds'].mean(),
                'error_rate': extractions['error'].notna().sum() / len(extractions),
                'avg_technical_skills': extractions['num_technical_skills'].mean(),
                'avg_soft_skills': extractions['num_soft_skills'].mean()
            }

        # Query stats
        queries = df[df['type'] == 'query']
        if not queries.empty:
            summary['query'] = {
                'total': len(queries),
                'avg_latency_ms': queries['latency_ms'].mean(),
                'avg_num_results': queries['num_results'].mean()
            }

        # Bias stats
        bias_events = df[df['type'] == 'bias_detection']
        if not bias_events.empty:
            summary['bias'] = {
                'total': len(bias_events),
                'high_severity_count': (bias_events['severity'] == 'high').sum(),
                'quarantine_rate': (bias_events['action'] == 'quarantine').sum() / len(bias_events)
            }

        # Retrieval quality stats
        retrieval_tests = df[df['type'] == 'retrieval_test']
        if not retrieval_tests.empty:
            summary['retrieval'] = {
                'total_tests': len(retrieval_tests),
                'hit_at_10': retrieval_tests['hit'].mean(),
                'mrr': retrieval_tests['reciprocal_rank'].mean(),
                'avg_rank': retrieval_tests[retrieval_tests['hit'] == 1]['rank'].mean() if (retrieval_tests['hit'] == 1).any() else None
            }

        return summary


# This file can be imported and used in notebooks or scripts
if __name__ == "__main__":
    print("Production Monitoring Module")
    print("Import this file to use: from Production_evaluation_monitoring import ProductionMonitor")

